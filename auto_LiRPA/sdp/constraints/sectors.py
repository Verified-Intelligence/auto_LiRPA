#########################################################################
##   This file is part of the auto_LiRPA library, a core part of the   ##
##   α,β-CROWN (alpha-beta-CROWN) neural network verifier developed    ##
##   by the α,β-CROWN Team                                             ##
##                                                                     ##
##   Copyright (C) 2020-2026 The α,β-CROWN Team                        ##
##   Team leaders:                                                     ##
##          Faculty:   Huan Zhang <huan@huan-zhang.com> (UIUC)         ##
##          Student:   Xiangru Zhong <xiangru4@illinois.edu> (UIUC)    ##
##                                                                     ##
##   See CONTRIBUTORS for all current and past developers in the team. ##
##                                                                     ##
##     This program is licensed under the BSD 3-Clause License,        ##
##        contained in the LICENSE file in the repository root.       ##
##                                                                     ##
#########################################################################
"""Sectors of activation functions: slope ranges and their anchor points.

A sector with anchor c in [l, u] is a slope range (A_lower, A_upper) such that
A_lower <= (sigma(z) - sigma(c)) / (z - c) <= A_upper for every z in [l, u]. Slope ranges are
rounded outward. The anchors broadcast against the interval endpoints, or have a trailing
dimension of s anchors per interval.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import Callable, Optional, Tuple

import torch
from torch import Tensor


# ----------------------------------------------------------------------
# The table of first anchors of tanh. Entry [i, j] is the float16 position
# theta = (anchor - lower) / (upper - lower) of the minimum-area anchor on the interval
# with midpoint grid[i] and half width grid[j]; the grid is 0, 0.05, ..., 20, then
# 20.5, 21, ..., 128. Written by assets/generate_tanh_sector_center_lookup.py.
# ----------------------------------------------------------------------
# Step of the fine part of the grid, and where the fine part ends.
_TANH_SECTOR_CENTER_LOOKUP_STEP = 0.05
_TANH_SECTOR_CENTER_LOOKUP_FINE_LIMIT = 20.0
# Step of the coarse part of the grid.
_TANH_SECTOR_CENTER_LOOKUP_COARSE_STEP = 0.5
# Number of grid values: 401 fine + 216 coarse. The table is 617 x 617.
_TANH_SECTOR_CENTER_LOOKUP_SIZE = 617
_TANH_SECTOR_CENTER_LOOKUP_ASSET = (
    Path(__file__).with_name("assets") / "tanh_sector_center_lookup_extended_f16.bin"
)


# ----------------------------------------------------------------------
# Input checks and broadcasting
# ----------------------------------------------------------------------
def library_range(operator, lower, upper):
    """Range of the library operator class `operator` on `[lower, upper]`.

    Its own `interval_propagate`, rounded outward there.
    """
    from ...operators.base import Interval
    interval = _library_node(operator).interval_propagate(Interval(lower, upper))
    return interval.lower, interval.upper


@lru_cache(maxsize=None)
def _library_node(operator):
    """One instance of the library operator class `operator`, for its `interval_propagate`."""
    return operator(options={})


def float32_interval(lower, upper):
    """`[lower, upper]` in float32, one float32 step outward if it came from another dtype."""
    low, high = lower.float(), upper.float()
    if lower.dtype != torch.float32:
        low = torch.nextafter(low, torch.full_like(low, -torch.inf))
    if upper.dtype != torch.float32:
        high = torch.nextafter(high, torch.full_like(high, torch.inf))
    return low, high


def _require_floating_tensor(name: str, value: Tensor) -> None:
    """Raise TypeError unless `value` (the argument `name`) is a floating-point tensor."""
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value)!r}")
    if not value.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype, got {value.dtype}")


def _promote_on_one_device(*values: Tensor) -> Tuple[Tensor, ...]:
    """Convert `(lower, upper, center)`, floating and on one device, to their common dtype."""
    for name, value in zip(("lower", "upper", "center"), values):
        _require_floating_tensor(name, value)

    device = values[0].device
    if any(value.device != device for value in values[1:]):
        raise ValueError("lower, upper, and center must be on the same device")

    dtype = values[0].dtype
    for value in values[1:]:
        dtype = torch.promote_types(dtype, value.dtype)
    return tuple(value.to(dtype=dtype) for value in values)


def _broadcast_bounds(lower: Tensor, upper: Tensor) -> Tuple[Tensor, Tensor]:
    """`lower` and `upper` in their common dtype, broadcast against each other."""
    _require_floating_tensor("lower", lower)
    _require_floating_tensor("upper", upper)
    if lower.device != upper.device:
        raise ValueError("lower and upper must be on the same device")
    dtype = torch.promote_types(lower.dtype, upper.dtype)
    return torch.broadcast_tensors(lower.to(dtype=dtype), upper.to(dtype=dtype))


def _validate_interval(lower: Tensor, upper: Tensor) -> None:
    """Raise ValueError unless every interval is finite with `lower < upper`.

    The anchor search divides by the width; `SDPActivation._sdp_interval` widens zero widths.
    """
    if not bool(torch.isfinite(lower).all() and torch.isfinite(upper).all()):
        raise ValueError("lower and upper must contain only finite values")
    if not bool((lower < upper).all()):
        raise ValueError("lower must be strictly less than upper elementwise")


def _validate_centers(lower: Tensor, upper: Tensor, center: Tensor) -> None:
    """Raise ValueError unless every anchor is finite and inside its interval."""
    if not bool(torch.isfinite(center).all()):
        raise ValueError("center must contain only finite values")
    if not bool(((lower <= center) & (center <= upper)).all()):
        raise ValueError("center must satisfy lower <= center <= upper")


def _validate_num_sectors(num_sectors: int) -> None:
    """Raise unless `num_sectors` is an integer `>= 1` (a bool is rejected)."""
    if isinstance(num_sectors, bool) or not isinstance(num_sectors, int):
        raise TypeError("num_sectors must be an integer")
    if num_sectors < 1:
        raise ValueError("num_sectors must be positive")


def _iteration_count(max_iterations: Optional[int], dtype: torch.dtype) -> int:
    """Bisection steps: `max_iterations`, by default `max(64, 2 * bits of dtype)`.

    Raises unless the result is an integer `>= 1` (a bool is rejected).
    """
    if max_iterations is None:
        max_iterations = max(64, 2 * torch.finfo(dtype).bits)
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer or None")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    return max_iterations


def _broadcast_sector_inputs(
    lower: Tensor,
    upper: Tensor,
    center: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Bring intervals and anchors to one dtype and shape, `(lower, upper, center)`.

    `center` is `[..., s]` (`s` anchors per interval; tried first, so `lower` `[N]` with
    `center` `[N, N]` pairs interval `i` with `center[i, :]`) or broadcasts against the
    intervals. Raises ValueError if neither fits.
    """
    lower, upper, center = _promote_on_one_device(lower, upper, center)
    lower, upper = torch.broadcast_tensors(lower, upper)

    # First layout: `center` is [..., s], s anchors for every interval.
    if center.ndim == lower.ndim + 1:
        try:
            torch.broadcast_shapes(lower.shape, center.shape[:-1])
            return torch.broadcast_tensors(lower.unsqueeze(-1), upper.unsqueeze(-1), center)
        except RuntimeError:
            pass

    # Second layout: ordinary broadcasting of all three tensors.
    try:
        return torch.broadcast_tensors(lower, upper, center)
    except RuntimeError as error:
        raise ValueError(
            "lower, upper, and center must be broadcastable; centers may "
            "optionally have one additional final sector dimension",
        ) from error


# ----------------------------------------------------------------------
# Searches shared by all activations: stationary points of the secant slope, and anchors
# ----------------------------------------------------------------------
# The slope range of one activation as a function:
# (lower, upper, center) -> (slope_lower, slope_upper), e.g. sin_sector_bounds.
SectorBoundsCallback = Callable[[Tensor, Tensor, Tensor], Tuple[Tensor, Tensor]]
# A residual R(x, c) whose zeros other than c are the stationary points of the secant slope.
ResidualCallback = Callable[[Tensor, Tensor], Tensor]

# The minimum-area anchor: the best of 201 equally spaced points, evaluated 32 at a time
# (temporaries stay [..., 32] on the large activation maps of convolutions), then 32
# golden-section steps.
_AREA_GRID_SIZE = 201
_AREA_GRID_CHUNK = 32
_GOLDEN_SECTION_STEPS = 32
_GOLDEN_RATIO = (5.0**0.5 - 1.0) / 2.0


def _opposite_sign(left_value: Tensor, right_value: Tensor) -> Tensor:
    """Whether `left_value` and `right_value` have strictly opposite signs (no product)."""
    return ((left_value < 0) & (right_value > 0)) | ((left_value > 0) & (right_value < 0))


def _bisect_stationary_root(
    residual: ResidualCallback,
    left: Tensor,
    right: Tensor,
    center: Tensor,
    active: Tensor,
    *,
    max_iterations: int,
    stop_early: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Bisect the brackets `[left, right]` around a zero of `residual(x, c)` where `active`.

    A fixed number of steps for all elements at once. With `stop_early` the loop ends once a
    step changes nothing, which gives the same result bit for bit. Returns the final
    `(left, right)`; a midpoint that is an exact zero becomes a bracket of zero width.
    """
    value_left = residual(left, center)
    checked = None
    for iteration in range(max_iterations):
        # Every eighth step: if step 8k - 1 returned its input, every later step would too.
        if stop_early and iteration % 8 == 0 and iteration:
            if all(torch.equal(now, before)
                   for now, before in zip((left, right, value_left), checked)):
                break
        if stop_early and iteration % 8 == 7:
            checked = (left, right, value_left)

        # .5 left + .5 right cannot overflow, unlike (left + right) / 2.
        middle = 0.5 * left + 0.5 * right
        value_middle = residual(middle, center)

        exact_root = active & (value_middle == 0)
        # Same sign as at the left end: the zero is in the right half, the left end moves.
        same_sign_as_left = active & _opposite_sign(-value_left, value_middle)

        new_left = torch.where(same_sign_as_left, middle, left)
        new_value_left = torch.where(same_sign_as_left, value_middle, value_left)
        new_right = torch.where(active & ~same_sign_as_left, middle, right)

        # A midpoint that is a zero exactly becomes a bracket of zero width.
        left = torch.where(exact_root, middle, new_left)
        right = torch.where(exact_root, middle, new_right)
        value_left = torch.where(exact_root, value_middle, new_value_left)

    return left, right


def _stationary_slope_range(
    split_points: Tensor,
    center: Tensor,
    secant_slope: ResidualCallback,
    residual: ResidualCallback,
    derivative: Callable[[Tensor], Tensor],
    *,
    max_iterations: int,
    refine: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Range of the secant slope from `center` over the pieces between sorted cut points.

    The candidates are the slopes to the cut points and, on every piece where the residual
    changes sign, `sigma'` at the stationary point bracketed there. `sigma'` must be monotone
    on each piece, so the two ends of the bracket enclose its value.

    Args:
        split_points: Sorted cut points `[..., k]`, among them the ends and the anchor.
        center: The anchors `[...]`.
        secant_slope: `(x, c) -> (sigma(x) - sigma(c)) / (x - c)`.
        residual: Its stationary residual `(x, c) -> R(x)`.
        derivative: `sigma'`.
        max_iterations: Bisection steps.
        refine: Where to search for stationary points, `[...]`; everywhere if None.

    Returns:
        `(slope_lower, slope_upper)`, `[...]`, before outward rounding.
    """
    root_center = center.unsqueeze(-1)
    point_slopes = secant_slope(split_points, root_center)
    slope_lower = point_slopes.min(dim=-1).values
    slope_upper = point_slopes.max(dim=-1).values

    # A sign change of R on a piece brackets a stationary point.
    segment_left = split_points[..., :-1]
    segment_right = split_points[..., 1:]
    residual_left = residual(segment_left, root_center)
    residual_right = residual(segment_right, root_center)
    active = (segment_right > segment_left) & _opposite_sign(residual_left, residual_right)
    if refine is not None:
        active = refine.unsqueeze(-1) & active
    root_left, root_right = _bisect_stationary_root(
        residual, segment_left, segment_right, root_center, active,
        max_iterations=max_iterations, stop_early=True)

    derivative_left = derivative(root_left)
    derivative_right = derivative(root_right)
    root_lower = torch.where(
        active, torch.minimum(derivative_left, derivative_right),
        torch.full_like(derivative_left, torch.inf)).min(dim=-1).values
    root_upper = torch.where(
        active, torch.maximum(derivative_left, derivative_right),
        torch.full_like(derivative_left, -torch.inf)).max(dim=-1).values
    return torch.minimum(slope_lower, root_lower), torch.maximum(slope_upper, root_upper)


def _clip(value: Tensor, low: Tensor, high: Tensor) -> Tensor:
    """`value` moved into `[low, high]`, where rounding may have put it just outside."""
    return torch.maximum(low, torch.minimum(high, value))


def _sector_area(
    lower: Tensor,
    upper: Tensor,
    center: Tensor,
    sector_bounds: SectorBoundsCallback,
) -> Tensor:
    """Area between the two lines of a sector: `.5 ((c - l)^2 + (u - c)^2) (A_up - A_low)`."""
    slope_lower, slope_upper = sector_bounds(lower, upper, center)
    # A slope range of negative width can only come from rounding.
    slope_width = (slope_upper - slope_lower).clamp_min(0)
    return 0.5 * ((center - lower).square() + (upper - center).square()) * slope_width


def _grid_minimum_index(
    lower: Tensor,
    upper: Tensor,
    sector_bounds: SectorBoundsCallback,
) -> Tensor:
    """Index of the grid point of smallest sector area; the leftmost one on a tie."""
    interval_width = upper - lower
    denominator = _AREA_GRID_SIZE - 1
    best_area = torch.full_like(lower, torch.inf)
    best_index = torch.zeros_like(lower, dtype=torch.long)
    for start in range(0, _AREA_GRID_SIZE, _AREA_GRID_CHUNK):
        stop = min(start + _AREA_GRID_CHUNK, _AREA_GRID_SIZE)
        fractions = torch.arange(start, stop, dtype=lower.dtype, device=lower.device) / denominator
        candidates = lower.unsqueeze(-1) + (interval_width.unsqueeze(-1) * fractions)
        candidates = _clip(candidates, lower.unsqueeze(-1), upper.unsqueeze(-1))
        areas = _sector_area(lower.unsqueeze(-1), upper.unsqueeze(-1), candidates, sector_bounds)
        chunk_area, chunk_offset = areas.min(dim=-1)
        # Strict '<': of equal areas the leftmost grid point is kept.
        improve = chunk_area < best_area
        best_area = torch.where(improve, chunk_area, best_area)
        best_index = torch.where(improve, chunk_offset + start, best_index)
    return best_index


def _golden_section_minimum(
    lower: Tensor,
    upper: Tensor,
    best_index: Tensor,
    sector_bounds: SectorBoundsCallback,
) -> Tensor:
    """Refine the grid minimum by golden-section search between grid points `best -+ 2`."""
    interval_width = upper - lower
    denominator = _AREA_GRID_SIZE - 1
    left_index = (best_index - 2).clamp_min(0)
    right_index = (best_index + 2).clamp_max(denominator)
    bracket_left = lower + interval_width * (left_index.to(dtype=lower.dtype) / denominator)
    bracket_right = lower + interval_width * (right_index.to(dtype=lower.dtype) / denominator)

    # Two interior points at the fractions 0.382 and 0.618 of the bracket.
    x_left = bracket_right - _GOLDEN_RATIO * (bracket_right - bracket_left)
    x_right = bracket_left + _GOLDEN_RATIO * (bracket_right - bracket_left)
    area_left = _sector_area(lower, upper, x_left, sector_bounds)
    area_right = _sector_area(lower, upper, x_right, sector_bounds)
    for _ in range(_GOLDEN_SECTION_STEPS):
        # Drop the part beyond the worse interior point; the kept one is again at a
        # golden-section position, so each step needs one new area.
        choose_left = area_left <= area_right
        new_bracket_left = torch.where(choose_left, bracket_left, x_left)
        new_bracket_right = torch.where(choose_left, x_right, bracket_right)
        new_point = torch.where(
            choose_left,
            new_bracket_right - _GOLDEN_RATIO * (new_bracket_right - new_bracket_left),
            new_bracket_left + _GOLDEN_RATIO * (new_bracket_right - new_bracket_left),
        )
        new_point = _clip(new_point, lower, upper)
        new_area = _sector_area(lower, upper, new_point, sector_bounds)

        # The kept interior point changes sides.
        x_left, x_right = (torch.where(choose_left, new_point, x_right),
                           torch.where(choose_left, x_left, new_point))
        area_left, area_right = (torch.where(choose_left, new_area, area_right),
                                 torch.where(choose_left, area_left, new_area))
        bracket_left, bracket_right = new_bracket_left, new_bracket_right

    return torch.where(area_left <= area_right, x_left, x_right)


def _minimum_area_center(
    lower: Tensor,
    upper: Tensor,
    sector_bounds: SectorBoundsCallback,
) -> Tensor:
    """The anchor of smallest sector area on every interval `[lower, upper]`, `[...]`.

    The area is not convex in the anchor: the best of 201 grid points, a golden-section search
    around it, then the best of that point, the ends, the midpoint and 0.
    """
    best_index = _grid_minimum_index(lower, upper, sector_bounds)
    local_center = _golden_section_minimum(lower, upper, best_index, sector_bounds)

    # The ends, the midpoint and 0 are exact minimizers the search only approaches (0 is clamped
    # into the interval). Sorted, so that the leftmost candidate wins ties.
    zero_or_endpoint = _clip(torch.zeros_like(lower), lower, upper)
    explicit = torch.stack(
        (lower, upper, 0.5 * lower + 0.5 * upper, local_center, zero_or_endpoint), dim=-1,
    ).sort(dim=-1).values
    explicit_area = _sector_area(lower.unsqueeze(-1), upper.unsqueeze(-1), explicit, sector_bounds)
    selected_index = explicit_area.argmin(dim=-1, keepdim=True)
    return explicit.gather(-1, selected_index).squeeze(-1)


def _minimax_centers_around_fixed(
    lower: Tensor,
    upper: Tensor,
    fixed_center: Tensor,
    num_sectors: int,
) -> Tensor:
    """Add `s - 1` anchors around the first anchor `c1` so that the largest gap is smallest.

    Of the `s + 1` gaps, `n` lie left of `c1`: the floor or the ceiling of
    `(s + 1) (c1 - lower) / (upper - lower)`, whichever has the smaller largest gap (the floor on
    a tie). Returns `[..., s]`, `c1` first, then the new anchors from left to right.
    """
    if num_sectors == 1:
        return fixed_center.unsqueeze(-1)

    interval_width = upper - lower
    # 1. Gaps left of c1: floor and ceiling of the balanced value, at least one per part
    #    (a part of length 0 then gets no new anchor).
    total_gaps = num_sectors + 1
    left_length = fixed_center - lower
    right_length = upper - fixed_center
    ideal_left_gaps = total_gaps * left_length / interval_width
    floor_left_gaps = ideal_left_gaps.floor().to(torch.long).clamp(1, total_gaps - 1)
    ceil_left_gaps = ideal_left_gaps.ceil().to(torch.long).clamp(1, total_gaps - 1)

    floor_left = floor_left_gaps.to(dtype=lower.dtype)
    ceil_left = ceil_left_gaps.to(dtype=lower.dtype)
    floor_gap = torch.maximum(
        left_length / floor_left,
        right_length / (total_gaps - floor_left),
    )
    ceil_gap = torch.maximum(
        left_length / ceil_left,
        right_length / (total_gaps - ceil_left),
    )
    # 2. The candidate with the smaller largest gap; the floor on a tie.
    left_gaps = torch.where(floor_gap <= ceil_gap, floor_left_gaps, ceil_left_gaps)
    right_gaps = total_gaps - left_gaps
    left_new_count = left_gaps - 1

    # 3. New anchors j = 1 .. s - 1: lower + j L / left_gaps for j <= left_new_count, then
    #    c1 + (j - left_new_count) R / right_gaps (L, R: the lengths of the two parts).
    point_number = torch.arange(1, num_sectors, dtype=torch.long, device=lower.device)
    point_number = point_number.view(*((1,) * lower.ndim), num_sectors - 1)
    left_gaps_float = left_gaps.to(dtype=lower.dtype).unsqueeze(-1)
    right_gaps_float = right_gaps.to(dtype=lower.dtype).unsqueeze(-1)
    point_number_float = point_number.to(dtype=lower.dtype)
    left_points = lower.unsqueeze(-1) + (
        point_number_float * left_length.unsqueeze(-1) / left_gaps_float
    )
    right_point_number = point_number - left_new_count.unsqueeze(-1)
    right_points = fixed_center.unsqueeze(-1) + (
        right_point_number.to(dtype=lower.dtype) * right_length.unsqueeze(-1) / right_gaps_float
    )
    new_centers = torch.where(
        point_number <= left_new_count.unsqueeze(-1),
        left_points,
        right_points,
    )
    new_centers = _clip(new_centers, lower.unsqueeze(-1), upper.unsqueeze(-1))
    return torch.cat((fixed_center.unsqueeze(-1), new_centers), dim=-1)


# ----------------------------------------------------------------------
# tanh: slope range, anchor search, anchor table
# ----------------------------------------------------------------------
def _sech_squared(value: Tensor) -> Tensor:
    """The derivative of tanh, `sech(x)^2`, as `(1 - tanh x) (1 + tanh x)`.

    Unlike `1 / cosh(x)^2` it cannot overflow, and unlike `1 - tanh(x)^2` it does not cancel.
    """
    tanh_value = torch.tanh(value)
    return (1.0 - tanh_value) * (1.0 + tanh_value)


def _sech(value: Tensor) -> Tensor:
    """`sech(x) = 2 e^{-|x|} / (1 + e^{-2|x|})`, which does not overflow for large `|x|`."""
    exp_negative_abs = torch.exp(-value.abs())
    return 2.0 * exp_negative_abs / (1.0 + exp_negative_abs.square())


def _secant_slope(value: Tensor, center: Tensor) -> Tensor:
    """Secant slope of tanh, `(tanh x - tanh c) / (x - c)`; `sech(c)^2` for `x = c`.

    For `|x - c| <= 1` it is `sinh(x - c) / (x - c) sech(x) sech(c)`, which does not cancel.
    """
    difference = value - center

    # sinh(d) / d for d = x - c, with its limit 1 at d = 0.
    safe_difference = torch.where(difference == 0, torch.ones_like(difference), difference)
    sinhc = torch.sinh(difference) / safe_difference
    sinhc = torch.where(difference == 0, torch.ones_like(sinhc), sinhc)
    nearby_slope = sinhc * _sech(value) * _sech(center)

    # The plain difference quotient, with the derivative at x = c.
    direct_slope = (torch.tanh(value) - torch.tanh(center)) / safe_difference
    direct_slope = torch.where(difference == 0, _sech_squared(center), direct_slope)
    return torch.where(difference.abs() <= 1.0, nearby_slope, direct_slope)


def _stationary_residual(value: Tensor, center: Tensor) -> Tensor:
    """Stationary residual of tanh, `R(x) = tanh'(x) (x - c) - (tanh x - tanh c)`.

    The secant slope `q` has `q'(x) = R(x) / (x - c)^2`: a zero of `R` other than `c` is a
    stationary point, where the line from the anchor touches the graph and `q = tanh'`.
    """
    difference = value - center
    return difference * (_sech_squared(value) - _secant_slope(value, center))


@torch.no_grad()
def _tanh_sector_bounds_raw(
    lower: Tensor,
    upper: Tensor,
    center: Tensor,
    *,
    max_iterations: Optional[int] = None,
    validate_inputs: bool = True,
) -> Tuple[Tensor, Tensor]:
    """Min and max of the tanh secant slope over `[lower, upper]`, before outward rounding.

    On a one-sided interval the ends give both. On an interval around 0 the maximum may be at one
    stationary point, on the other side of 0 from `c`; it is bracketed by bisection and `sech^2`
    is taken at the bracket end nearer 0, which can only be larger.
    """
    lower, upper, center = _broadcast_sector_inputs(lower, upper, center)
    if validate_inputs:
        _validate_interval(lower, upper)
        _validate_centers(lower, upper, center)
    max_iterations = _iteration_count(max_iterations, lower.dtype)

    # 1. Slopes from the anchor to the two ends of the interval.
    secant_lower_endpoint = _secant_slope(lower, center)
    secant_upper_endpoint = _secant_slope(upper, center)

    # 2. Where the interval lies relative to the inflection point 0.
    nonnegative_interval = lower >= 0
    nonpositive_interval = upper <= 0
    crossing_interval = ~(nonnegative_interval | nonpositive_interval)

    # 3. Crossing intervals, lower slope: the smaller of the two end slopes.
    crossing_lower = torch.minimum(secant_lower_endpoint, secant_upper_endpoint)

    # 4. Crossing intervals, upper slope: the end slopes, q(c) = tanh'(c) and, below, the
    #    slope at the stationary point.
    derivative_at_center = _sech_squared(center)
    crossing_upper = torch.maximum(
        torch.maximum(secant_lower_endpoint, secant_upper_endpoint),
        derivative_at_center,
    )

    # An anchor within the tolerance of 0 gets the upper slope 1 = tanh'(0), valid for any
    # anchor (no secant of tanh is steeper); 8 eps where the dtype cannot resolve 1e-10.
    zero_tolerance = max(1.0e-10, 8.0 * torch.finfo(lower.dtype).eps)
    tolerance = torch.as_tensor(zero_tolerance, dtype=lower.dtype, device=lower.device)
    center_is_zero = center.abs() <= tolerance
    crossing_upper = torch.where(
        crossing_interval & center_is_zero,
        torch.ones_like(crossing_upper),
        crossing_upper,
    )

    # 5. Anchor left of 0: R is monotone on x > 0, so a sign change on [tolerance, upper]
    #    brackets the stationary point. One nearer to 0 is skipped: its slope exceeds
    #    tanh'(c) by less than 4 tolerance^2, far less than one unit in the last place of 1.
    positive_left = torch.full_like(center, zero_tolerance)
    positive_right = upper
    positive_value_left = _stationary_residual(positive_left, center)
    positive_value_right = _stationary_residual(positive_right, center)
    positive_root = (
        crossing_interval
        & (center < -tolerance)
        & (positive_right > positive_left)
        & _opposite_sign(positive_value_left, positive_value_right)
    )
    positive_left, positive_right = _bisect_stationary_root(
        _stationary_residual,
        positive_left,
        positive_right,
        center,
        positive_root,
        max_iterations=max_iterations,
    )

    # q = sech^2 at the stationary point; sech^2 decreases on x > 0, so the left end of the
    # bracket gives an upper bound. -inf where there is no stationary point.
    negative_infinity = torch.full_like(center, -torch.inf)
    positive_candidate = torch.where(positive_root, _sech_squared(positive_left), negative_infinity)
    crossing_upper = torch.maximum(crossing_upper, positive_candidate)

    # 6. Anchor right of 0: the mirror image, on [lower, -tolerance].
    negative_left = lower
    negative_right = torch.full_like(center, -zero_tolerance)
    negative_value_left = _stationary_residual(negative_left, center)
    negative_value_right = _stationary_residual(negative_right, center)
    negative_root = (
        crossing_interval
        & (center > tolerance)
        & (negative_right > negative_left)
        & _opposite_sign(negative_value_left, negative_value_right)
    )
    negative_left, negative_right = _bisect_stationary_root(
        _stationary_residual,
        negative_left,
        negative_right,
        center,
        negative_root,
        max_iterations=max_iterations,
    )

    # sech^2 increases on x < 0: here the right end of the bracket gives the upper bound.
    negative_candidate = torch.where(
        negative_root, _sech_squared(negative_right), negative_infinity
    )
    crossing_upper = torch.maximum(crossing_upper, negative_candidate)

    # 7. On a one-sided interval q is monotone: the end slopes are the extremes.
    slope_lower = torch.where(
        nonnegative_interval,
        secant_upper_endpoint,
        torch.where(
            nonpositive_interval,
            secant_lower_endpoint,
            crossing_lower,
        ),
    )
    slope_upper = torch.where(
        nonnegative_interval,
        secant_lower_endpoint,
        torch.where(
            nonpositive_interval,
            secant_upper_endpoint,
            crossing_upper,
        ),
    )
    return slope_lower, slope_upper


def _tanh_area_bounds(lower: Tensor, upper: Tensor, center: Tensor) -> Tuple[Tensor, Tensor]:
    """Slope range of tanh for ranking anchors by area (`_minimum_area_center`).

    The area only ranks candidates, so 32 bisection steps suffice, and the search passes only
    points of the interval, so the inputs are not checked.
    """
    return _tanh_sector_bounds_raw(lower, upper, center, max_iterations=32, validate_inputs=False)


@torch.no_grad()
def area_first_minimax_tanh_sector_centers(
    lower: Tensor,
    upper: Tensor,
    num_sectors: int,
) -> Tensor:
    """The `s` sector anchors of tanh on `[lower, upper]`, by direct search.

    The first anchor minimizes the sector area (`_minimum_area_center`); the others minimize
    the largest gap (`_minimax_centers_around_fixed`). Every point of the interval is a valid
    anchor. Returns `[..., s]`, the minimum-area anchor first.
    """
    _validate_num_sectors(num_sectors)
    lower, upper = _broadcast_bounds(lower, upper)
    _validate_interval(lower, upper)
    fixed_center = _minimum_area_center(lower, upper, _tanh_area_bounds)
    return _minimax_centers_around_fixed(lower, upper, fixed_center, num_sectors)


@lru_cache(maxsize=None)
def _tanh_sector_center_lookup_table(device: torch.device, dtype: torch.dtype) -> Tensor:
    """The table of first anchors of tanh, `[617, 617]`, read once per (device, dtype).

    Rows are `|midpoint|` and columns half widths on the grid above; column 0 (half width 0)
    is never read. Raises RuntimeError if the file is missing, of the wrong size or not finite.
    """
    expected_entries = _TANH_SECTOR_CENTER_LOOKUP_SIZE**2
    expected_bytes = expected_entries * torch.tensor([], dtype=torch.float16).element_size()
    try:
        payload = _TANH_SECTOR_CENTER_LOOKUP_ASSET.read_bytes()
    except OSError as error:
        raise RuntimeError(
            "The tanh sector-center lookup asset is unavailable: "
            f"{_TANH_SECTOR_CENTER_LOOKUP_ASSET}"
        ) from error
    if len(payload) != expected_bytes:
        raise RuntimeError(
            "The tanh sector-center lookup asset has an invalid size: "
            f"expected {expected_bytes} bytes, got {len(payload)}."
        )

    # torch.frombuffer expects a writable buffer, hence the bytearray copy (about 744 KiB).
    table = torch.frombuffer(bytearray(payload), dtype=torch.float16, count=expected_entries)
    table = table.reshape(_TANH_SECTOR_CENTER_LOOKUP_SIZE, _TANH_SECTOR_CENTER_LOOKUP_SIZE)
    if not bool(torch.isfinite(table).all().item()):
        raise RuntimeError("The tanh sector-center lookup contains nonfinite values.")
    return table.to(device=device, dtype=dtype)


@torch.no_grad()
def lookup_area_first_minimax_tanh_sector_centers(
    lower: Tensor,
    upper: Tensor,
    num_sectors: int,
) -> Tensor:
    """The `s` sector anchors of tanh, with the first one read from the table.

    `|midpoint|` and half width are rounded to the grid and `theta` is mirrored (`1 - theta`)
    for a negative midpoint, as tanh is odd; intervals beyond the grid use the direct search. The
    anchor is a position inside the interval and its slopes are computed at run time, so the table
    can cost tightness, never validity. Layout as `area_first_minimax_tanh_sector_centers`.
    """
    _validate_num_sectors(num_sectors)
    lower, upper = _broadcast_bounds(lower, upper)
    _validate_interval(lower, upper)
    shape = lower.shape
    lower_flat = lower.reshape(-1)
    upper_flat = upper.reshape(-1)
    # 1. Midpoint and half width of every interval, as flat vectors.
    midpoint = 0.5 * lower_flat + 0.5 * upper_flat
    half_width = 0.5 * (upper_flat - lower_flat)

    step = _TANH_SECTOR_CENTER_LOOKUP_STEP
    # Indexed by |midpoint|, theta mirrored for a negative midpoint: half the table, and an
    # interval and its mirror image get mirrored anchors.
    midpoint_count = radius_count = _TANH_SECTOR_CENTER_LOOKUP_SIZE

    def grid_index(value):
        """Index of the grid value nearest to `value >= 0`; 617 and above are beyond the grid."""
        fine_limit = _TANH_SECTOR_CENTER_LOOKUP_FINE_LIMIT
        return torch.where(
            value <= fine_limit,
            torch.round(value / step),
            fine_limit / step
            + torch.round((value - fine_limit) / _TANH_SECTOR_CENTER_LOOKUP_COARSE_STEP),
        ).to(torch.long)

    midpoint_index = grid_index(midpoint.abs())
    # Column 0 is half width 0; a narrower interval uses column 1, the narrowest in the table.
    radius_index = grid_index(half_width).clamp_min(1)
    # Inside the table: |midpoint| and half width up to about 128. A |midpoint| beyond the range
    # of int64 casts to a negative index, hence the test >= 0.
    in_lookup = (
        (midpoint_index >= 0) & (midpoint_index < midpoint_count) & (radius_index < radius_count)
    )

    # 2. theta from the table, mirrored for a negative midpoint.
    theta = torch.empty_like(lower_flat)
    if bool(in_lookup.any().item()):
        table = _tanh_sector_center_lookup_table(lower.device, lower.dtype)
        lookup_midpoint_index = midpoint_index[in_lookup]
        lookup_radius_index = radius_index[in_lookup]
        selected_theta = table[lookup_midpoint_index, lookup_radius_index]
        theta[in_lookup] = torch.where(
            midpoint[in_lookup] < 0, 1.0 - selected_theta, selected_theta
        )

    # Intervals outside the table: theta of the anchor from the direct search.
    outside_lookup = ~in_lookup
    if bool(outside_lookup.any().item()):
        exact_center = area_first_minimax_tanh_sector_centers(
            lower_flat[outside_lookup],
            upper_flat[outside_lookup],
            1,
        ).squeeze(-1)
        theta[outside_lookup] = (
            (exact_center - lower_flat[outside_lookup])
            / (upper_flat[outside_lookup] - lower_flat[outside_lookup])
        ).clamp(0.0, 1.0)

    # 3. The first anchor, clamped against rounding outside the interval.
    fixed_center = (lower_flat + theta * (upper_flat - lower_flat)).reshape(shape)
    fixed_center = _clip(fixed_center, lower, upper)
    # 4. The other s - 1 anchors.
    return _minimax_centers_around_fixed(lower, upper, fixed_center, num_sectors)


@torch.no_grad()
def tanh_sector_bounds(
    lower: Tensor,
    upper: Tensor,
    center: Tensor,
    *,
    max_iterations: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """Slope range of tanh on `[lower, upper]` seen from the anchors `center`.

    The tightest `(A_lower, A_upper)` with `A_lower <= (tanh z - tanh c) / (z - c) <= A_upper`,
    moved outward by one unit in the last place; `harden_sector_numbers` adds the allowance
    for the rounding of the evaluation.
    """
    slope_lower, slope_upper = _tanh_sector_bounds_raw(
        lower, upper, center, max_iterations=max_iterations
    )

    # One unit in the last place outward: lower slope down, upper slope up.
    slope_lower = torch.nextafter(slope_lower, torch.full_like(slope_lower, -torch.inf))
    slope_upper = torch.nextafter(slope_upper, torch.full_like(slope_upper, torch.inf))
    return slope_lower, slope_upper


# ----------------------------------------------------------------------
# The anchor search for any activation
# ----------------------------------------------------------------------
@torch.no_grad()
def area_first_minimax_sector_centers(
    lower: Tensor,
    upper: Tensor,
    num_sectors: int,
    sector_bounds: SectorBoundsCallback,
) -> Tensor:
    """The `s` sector anchors on `[lower, upper]` for any activation.

    The search of `area_first_minimax_tanh_sector_centers` with another slope range.

    Args:
        lower, upper: The intervals, `lower < upper`.
        num_sectors: Number of anchors `s`.
        sector_bounds: The slope range `(lower, upper, center) -> (A_lower, A_upper)`; called
            with three `[...]` tensors and with ends `[..., 1]` against candidates
            `[..., k]`.

    Returns:
        The anchors `[..., s]`, the minimum-area anchor first.
    """
    _validate_num_sectors(num_sectors)
    if not callable(sector_bounds):
        raise TypeError("sector_bounds must be callable")
    lower, upper = _broadcast_bounds(lower, upper)
    _validate_interval(lower, upper)
    fixed_center = _minimum_area_center(lower, upper, sector_bounds)
    return _minimax_centers_around_fixed(lower, upper, fixed_center, num_sectors)


# ----------------------------------------------------------------------
# Sigmoid (through tanh)
# ----------------------------------------------------------------------
@torch.no_grad()
def sigmoid_sector_bounds(
    lower: Tensor,
    upper: Tensor,
    center: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Slope range of the sigmoid: a quarter of that of tanh on the halved interval and anchors.

    From `sigmoid(x) = (1 + tanh(x / 2)) / 2`; the scalings are exact, so the rounding is that of
    `tanh_sector_bounds`.
    """
    slope_lower, slope_upper = tanh_sector_bounds(lower * 0.5, upper * 0.5, center * 0.5)
    return slope_lower * 0.25, slope_upper * 0.25


@torch.no_grad()
def area_first_minimax_sigmoid_sector_centers(
    lower: Tensor,
    upper: Tensor,
    num_sectors: int,
) -> Tensor:
    """The `s` sector anchors of the sigmoid: twice those of tanh on the halved interval.

    Its sectors are those of tanh scaled by 2 in width and 1/2 in height, so the areas rank alike.
    """
    _validate_num_sectors(num_sectors)
    return 2.0 * area_first_minimax_tanh_sector_centers(lower * 0.5, upper * 0.5, num_sectors)


@torch.no_grad()
def lookup_area_first_minimax_sigmoid_sector_centers(
    lower: Tensor,
    upper: Tensor,
    num_sectors: int,
) -> Tensor:
    """The `s` sector anchors of the sigmoid, with the first anchor of tanh from the table."""
    _validate_num_sectors(num_sectors)
    return 2.0 * lookup_area_first_minimax_tanh_sector_centers(
        lower * 0.5, upper * 0.5, num_sectors
    )


# ----------------------------------------------------------------------
# GELU(x) = x Phi(x), the exact GELU (not its tanh approximation). Since
# GELU'' = (2 - x^2) phi, it is convex on [-sqrt(2), sqrt(2)] and concave outside.
# ----------------------------------------------------------------------
def _normal_cdf(value: Tensor) -> Tensor:
    """`Phi(x) = erfc(-x / sqrt(2)) / 2`, accurate also for large negative `x`."""
    sqrt_two = math.sqrt(2.0)
    return 0.5 * torch.erfc(-value / sqrt_two)


def _normal_pdf(value: Tensor) -> Tensor:
    """Standard normal density, `phi(x) = exp(-x^2 / 2) / sqrt(2 pi)`."""
    inverse_sqrt_two_pi = 1.0 / math.sqrt(2.0 * math.pi)
    return inverse_sqrt_two_pi * torch.exp(-0.5 * value.square())


def _gelu_value(value: Tensor) -> Tensor:
    """`GELU(x) = x Phi(x)`, elementwise."""
    return value * _normal_cdf(value)


def _gelu_derivative(value: Tensor) -> Tensor:
    """`GELU'(x) = Phi(x) + x phi(x)`, elementwise."""
    return _normal_cdf(value) + value * _normal_pdf(value)


def _gelu_secant_slope(value: Tensor, center: Tensor) -> Tensor:
    """Secant slope of GELU, `(GELU(x) - GELU(c)) / (x - c)`; `GELU'(c)` for `x = c`.

    For `|x - c| <= 1/4`, where the difference would cancel, it is the mean of `GELU'` over the
    segment by 8-point Gauss-Legendre quadrature, whose error there is far below float64 rounding.
    """
    value, center = torch.broadcast_tensors(value, center)
    difference = value - center
    safe_difference = torch.where(difference == 0, torch.ones_like(difference), difference)
    direct = (_gelu_value(value) - _gelu_value(center)) / safe_difference

    # Nodes and weights of 8-point Gauss-Legendre quadrature on [-1, 1].
    nodes = value.new_tensor(
        (
            -0.9602898564975363,
            -0.7966664774136267,
            -0.5255324099163290,
            -0.1834346424956498,
            0.1834346424956498,
            0.5255324099163290,
            0.7966664774136267,
            0.9602898564975363,
        )
    )
    weights = value.new_tensor(
        (
            0.1012285362903763,
            0.2223810344533745,
            0.3137066458778873,
            0.3626837833783620,
            0.3626837833783620,
            0.3137066458778873,
            0.2223810344533745,
            0.1012285362903763,
        )
    )
    near_center = difference.abs() <= 0.25
    midpoint = 0.5 * value + 0.5 * center
    half_difference = 0.5 * difference
    quadrature_points = midpoint.unsqueeze(-1) + half_difference.unsqueeze(-1) * nodes
    quadrature = 0.5 * (_gelu_derivative(quadrature_points) * weights).sum(dim=-1)
    # Both formulas everywhere: boolean indexing would give data-dependent sizes and a GPU
    # synchronization in every bisection step.
    slope = torch.where(near_center, quadrature, direct)
    return torch.where(difference == 0, _gelu_derivative(center), slope)


def _gelu_stationary_residual(value: Tensor, center: Tensor) -> Tensor:
    """Stationary residual of GELU, `R(x) = GELU'(x) (x - c) - (GELU(x) - GELU(c))`."""
    difference = value - center
    return difference * (_gelu_derivative(value) - _gelu_secant_slope(value, center))


@torch.no_grad()
def gelu_sector_bounds(
    lower: Tensor,
    upper: Tensor,
    center: Tensor,
    *,
    max_iterations: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """Slope range of GELU on `[lower, upper]` seen from the anchors `center`.

    The interval is cut at the anchor and at the inflection points `+-sqrt(2)`; on each piece a
    sign change of the residual brackets a stationary point, where the slope is `GELU'`. Where the
    arithmetic overflows: the range of `GELU'` on the real line, about `[-0.129, 1.129]`.
    Rounded outward by `32 eps max(1, |slope|)` and one unit in the last place.
    """
    lower, upper, center = _broadcast_sector_inputs(lower, upper, center)
    _validate_interval(lower, upper)
    _validate_centers(lower, upper, center)
    max_iterations = _iteration_count(max_iterations, lower.dtype)

    # 1. Sorted cut points [..., 5]: the ends, the anchor and +-sqrt(2), clamped into the
    #    interval (which only adds pieces of zero width).
    sqrt_two = lower.new_tensor(math.sqrt(2.0))
    negative_inflection = (-sqrt_two).clamp(min=lower, max=upper)
    positive_inflection = sqrt_two.clamp(min=lower, max=upper)
    split_points = torch.stack(
        (lower, negative_inflection, center, positive_inflection, upper), dim=-1,
    ).sort(dim=-1).values

    # 2. The slopes to the cut points and at the stationary points of the four pieces, on each
    #    of which GELU' is monotone, and GELU'(c).
    slope_lower, slope_upper = _stationary_slope_range(
        split_points, center, _gelu_secant_slope, _gelu_stationary_residual, _gelu_derivative,
        max_iterations=max_iterations)
    derivative_center = _gelu_derivative(center)
    slope_lower = torch.minimum(slope_lower, derivative_center)
    slope_upper = torch.maximum(slope_upper, derivative_center)

    # 3. Where a difference to the anchor overflowed or a slope is not finite: the range
    #    of GELU' on the real line, [GELU'(-sqrt(2)), GELU'(sqrt(2))].
    unsafe = (
        ~torch.isfinite(lower - center)
        | ~torch.isfinite(upper - center)
        | ~torch.isfinite(slope_lower)
        | ~torch.isfinite(slope_upper)
    )
    global_lower = _gelu_derivative(-sqrt_two)
    global_upper = _gelu_derivative(sqrt_two)
    slope_lower = torch.where(unsafe, global_lower, slope_lower)
    slope_upper = torch.where(unsafe, global_upper, slope_upper)

    # 4. Outward rounding for Phi, phi, the quadrature and the quotient: 32 eps relative,
    #    at least absolute (slopes near 0 on the negative side), then one unit in the last place.
    eps = torch.finfo(slope_lower.dtype).eps
    lower_scale = slope_lower.abs().clamp_min(1.0)
    upper_scale = slope_upper.abs().clamp_min(1.0)
    slope_lower = slope_lower - 32.0 * eps * lower_scale
    slope_upper = slope_upper + 32.0 * eps * upper_scale
    slope_lower = torch.nextafter(slope_lower, torch.full_like(slope_lower, -torch.inf))
    slope_upper = torch.nextafter(slope_upper, torch.full_like(slope_upper, torch.inf))
    return slope_lower, slope_upper


@torch.no_grad()
def area_first_minimax_gelu_sector_centers(
    lower: Tensor,
    upper: Tensor,
    num_sectors: int,
) -> Tensor:
    """The `s` sector anchors of GELU, by `area_first_minimax_sector_centers`.

    An interval whose width overflows gets fixed anchors at 1/2, 1/4 and 3/4 of it (for `s <= 3`
    only; a larger `s` raises KeyError). Returns `[..., s]`.
    """
    _validate_num_sectors(num_sectors)
    lower, upper = _broadcast_bounds(lower, upper)
    _validate_interval(lower, upper)

    # The width can overflow although both ends are finite; such intervals get the fixed
    # anchors (1 - t) lower + t upper, t = 1/2, 1/4, 3/4, which do not need it.
    flat_lower = lower.reshape(-1)
    flat_upper = upper.reshape(-1)
    finite_width = torch.isfinite(flat_upper - flat_lower)
    centers = lower.new_empty((flat_lower.numel(), num_sectors))
    if bool(finite_width.any()):
        centers[finite_width] = area_first_minimax_sector_centers(
            flat_lower[finite_width], flat_upper[finite_width], num_sectors, gelu_sector_bounds
        )
    if bool((~finite_width).any()):
        fractions = {
            1: (0.5,),
            2: (0.5, 0.25),
            3: (0.5, 0.25, 0.75),
        }[num_sectors]
        fractions = lower.new_tensor(fractions)
        unsafe_lower = flat_lower[~finite_width].unsqueeze(-1)
        unsafe_upper = flat_upper[~finite_width].unsqueeze(-1)
        centers[~finite_width] = (1 - fractions) * unsafe_lower + fractions * unsafe_upper
    return centers.reshape(*lower.shape, num_sectors)


# ----------------------------------------------------------------------
# Sine: its derivative is cosine and it has an inflection point every pi.
# ----------------------------------------------------------------------
def _periodic_slope_allowance(lower: Tensor, upper: Tensor) -> Tensor:
    """Rounding allowance `64 eps + 4 eps max(|lower|, |upper|)` of a sector slope of sine."""
    eps = torch.finfo(lower.dtype).eps
    return 64.0 * eps + 4.0 * eps * torch.maximum(lower.abs(), upper.abs())


def _sin_secant_slope(value: Tensor, center: Tensor) -> Tensor:
    """Secant slope of sine, `(sin x - sin c) / (x - c)`; `cos c` for `x = c`.

    Evaluated as `cos((x + c) / 2) sin(d) / d`, `d = (x - c) / 2`, which does not cancel;
    `sin(d) / d` is `torch.sinc(d / pi)`.
    """
    value, center = torch.broadcast_tensors(value, center)
    difference = value - center
    midpoint = 0.5 * value + 0.5 * center
    return torch.cos(midpoint) * torch.sinc((0.5 / math.pi) * difference)


def _sin_stationary_residual(value: Tensor, center: Tensor) -> Tensor:
    """Stationary residual of sine, `R(x) = cos(x) (x - c) - (sin x - sin c)`."""
    difference = value - center
    return difference * (torch.cos(value) - _sin_secant_slope(value, center))


@torch.no_grad()
def sin_sector_bounds(
    lower: Tensor,
    upper: Tensor,
    center: Tensor,
    *,
    max_iterations: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """Slope range of sine on `[lower, upper]` seen from the anchors `center`.

    An interval shorter than `2 pi` is cut at the anchor and at the multiples of `pi` inside it,
    as for GELU; a longer one gets the range of cosine on it (mean value theorem). Rounded outward
    by `64 eps + 4 eps max(|lower|, |upper|)` (a margin over the rounding of arguments as large as
    the ends, not a derived bound) and one unit in the last place, kept in `[-1, 1]`.
    """
    lower, upper, center = _broadcast_sector_inputs(lower, upper, center)
    _validate_interval(lower, upper)
    _validate_centers(lower, upper, center)
    max_iterations = _iteration_count(max_iterations, lower.dtype)

    # 1. Intervals shorter than 2 pi are refined; the others get the range of cosine in
    #    step 4 and, until then, the dummy interval [0, 1] with anchor 0.5.
    width = upper - lower
    refine = torch.isfinite(width) & (width < 2.0 * math.pi)
    work_lower = torch.where(refine, lower, torch.zeros_like(lower))
    work_upper = torch.where(refine, upper, torch.ones_like(upper))
    work_center = torch.where(refine, center, 0.5 * torch.ones_like(center))

    # 2. Sorted cut points [..., 6]: the ends, the anchor and k pi, (k + 1) pi, (k + 2) pi
    #    with k = floor(lower / pi), clamped into the interval.
    pi = torch.as_tensor(math.pi, dtype=lower.dtype, device=lower.device)
    base_period = torch.floor(work_lower / pi)
    offsets = torch.arange(3, dtype=lower.dtype, device=lower.device)
    periodic_points = ((base_period.unsqueeze(-1) + offsets) * pi).clamp(
        min=work_lower.unsqueeze(-1), max=work_upper.unsqueeze(-1)
    )
    split_points = torch.cat(
        (work_lower.unsqueeze(-1), periodic_points, work_center.unsqueeze(-1),
         work_upper.unsqueeze(-1)), dim=-1,
    ).sort(dim=-1).values

    # 3. The slopes to the cut points (cos(c) at the anchor) and at the stationary points of the
    #    five pieces; cos is monotone between multiples of pi.
    slope_lower, slope_upper = _stationary_slope_range(
        split_points, work_center, _sin_secant_slope, _sin_stationary_residual, torch.cos,
        max_iterations=max_iterations, refine=refine)

    # 4. Long intervals: the range of the derivative cos on the interval.
    from ...operators.trigonometric import BoundCos
    derivative_lower, derivative_upper = library_range(BoundCos, lower, upper)
    slope_lower = torch.where(refine, slope_lower, derivative_lower)
    slope_upper = torch.where(refine, slope_upper, derivative_upper)

    # 5. Outward rounding and one unit in the last place, never beyond [-1, 1].
    allowance = _periodic_slope_allowance(lower, upper)
    slope_lower = (slope_lower - allowance).clamp(min=-1.0, max=1.0)
    slope_upper = (slope_upper + allowance).clamp(min=-1.0, max=1.0)
    slope_lower = torch.nextafter(slope_lower, torch.full_like(slope_lower, -torch.inf))
    slope_upper = torch.nextafter(slope_upper, torch.full_like(slope_upper, torch.inf))
    return slope_lower.clamp_min(-1.0), slope_upper.clamp_max(1.0)


@torch.no_grad()
def area_first_minimax_sin_sector_centers(
    lower: Tensor,
    upper: Tensor,
    num_sectors: int,
) -> Tensor:
    """The `s` sector anchors of sine, by `area_first_minimax_sector_centers`."""
    return area_first_minimax_sector_centers(lower, upper, num_sectors, sin_sector_bounds)


# ----------------------------------------------------------------------
# ReLU: convex, so the secant slope q from c is nondecreasing and its range on [l, u] is
# [q(l), q(u)]. The slopes (0, 1 or u / (u - l)) are rounded outward to float32 here, so
# harden_sector_numbers adds nothing (sdp_sector_slope_allowance = 0).
# ----------------------------------------------------------------------
# The anchors of ReLU, in the order relu_sector_centers returns them.
_RELU_ANCHORS = ('zero', 'upper', 'lower')


def relu_sector_centers(lower: Tensor, upper: Tensor, num_sectors: int) -> Tensor:
    """Up to three anchors of ReLU per interval, `0, u, l` in this order, float32 `[..., s]`.

    The sector at zero is the constraint `y (y - z) <= 0` of SDP-CROWN.
    """
    if not 0 <= num_sectors <= len(_RELU_ANCHORS):
        raise ValueError('A ReLU layer has at most three sectors (anchors 0, u and l).')
    low, high = float32_interval(lower, upper)
    anchors = (torch.zeros_like(low), high, low)
    return torch.stack(anchors[:num_sectors], -1)


def _relu_sector(low: Tensor, high: Tensor, anchor: str) -> Tuple[Tensor, Tensor]:
    r"""Slope range of ReLU on `[l, u]` seen from one anchor, float64.

        anchor 0    [0 if l < 0 else 1,  1 if u > 0 else 0]
        anchor u    [u / (u - l) if l < 0 < u, 1 if l >= 0, 0 if u <= 0;  1 if u > 0 else 0]
        anchor l    [0 if l < 0 else 1;  u / (u - l) if l < 0 < u, 1 if l >= 0, 0 if u <= 0]
    """
    unstable = (low < 0) & (high > 0)
    width = torch.where(unstable, high - low, torch.ones_like(low))
    ratio = torch.where(unstable, high / width, (low >= 0).double())
    ones, zeros = torch.ones_like(low), torch.zeros_like(low)
    if anchor == 'zero':
        return torch.where(low < 0, zeros, ones), torch.where(high > 0, ones, zeros)
    if anchor == 'upper':
        return ratio, torch.where(high > 0, ones, zeros)
    return torch.where(low < 0, zeros, ones), ratio


def relu_sector_bounds(lower: Tensor, upper: Tensor, center: Tensor) -> Tuple[Tensor, Tensor]:
    """Slope ranges of ReLU seen from the anchors of `relu_sector_centers`.

    `lower, upper` are `[..., 1]` and `center` `[..., s]`; computed in float64 on the
    float32 interval and rounded outward to float32.
    """
    low, high = (value.double() for value in float32_interval(lower, upper))
    parts = [_relu_sector(low, high, anchor) for anchor in _RELU_ANCHORS[:center.shape[-1]]]
    slope_lower, slope_upper = (torch.cat(values, -1) for values in zip(*parts))
    down = slope_lower.float()
    down = torch.where(down.double() > slope_lower,
                       torch.nextafter(down, torch.full_like(down, -torch.inf)), down)
    up = slope_upper.float()
    up = torch.where(up.double() < slope_upper,
                     torch.nextafter(up, torch.full_like(up, torch.inf)), up)
    return down, up


# ----------------------------------------------------------------------
# Rounding allowances of the sector constraints
# ----------------------------------------------------------------------
def harden_sector_numbers(node, Z_tilde, A_lower, A_upper):
    """Move sector slopes outward by an allowance for the rounding of their evaluation.

    The value `sigma(zt)` at an anchor is not covered by wider slopes (at `z = zt` a sector
    constraint reads `(sigma(zt) - v)^2 <= 0`); its error is the `sigma_error` from
    `quadratic_bounds.centered_activation_difference`, paid in `theorem.general.sector_terms`.

    Args:
        node: The activation node; its `sdp_sector_slope_allowance` is `k` below (0 for
            ReLU, whose slopes are returned unchanged).
        Z_tilde: The anchors; `eps` is that of their dtype.
        A_lower, A_upper: The slope ranges, shaped like `Z_tilde`.

    Returns:
        `(A_lower, A_upper)` moved outward by `k eps (1 + |A_lower| + |A_upper|)` and one unit
        in the last place.
    """
    factor = node.sdp_sector_slope_allowance
    if factor == 0:
        return A_lower, A_upper
    eps = torch.finfo(Z_tilde.dtype).eps
    allowance = factor * eps * (1 + A_lower.abs() + A_upper.abs())
    lower = torch.nextafter(A_lower - allowance, torch.full_like(A_lower, -torch.inf))
    upper = torch.nextafter(A_upper + allowance, torch.full_like(A_upper, torch.inf))
    return lower, upper
