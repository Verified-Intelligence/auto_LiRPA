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
"""Regenerate the tanh sector anchor table tanh_sector_center_lookup_extended_f16.bin.

Run from the repository root:

    python auto_LiRPA/sdp/constraints/assets/generate_tanh_sector_center_lookup.py

The table holds float16 relative anchor positions for nonnegative midpoints (tanh is odd). The
sector slopes are not stored; they are computed at run time.
"""

from pathlib import Path
import sys

import torch

# The repository root, so that the package is found without installing it.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from auto_LiRPA.sdp.constraints import sectors  # pylint: disable=wrong-import-position


def grid(device):
    """The grid of |midpoint| and half width that sectors.py reads the table on."""
    step = sectors._TANH_SECTOR_CENTER_LOOKUP_STEP
    limit = sectors._TANH_SECTOR_CENTER_LOOKUP_FINE_LIMIT
    coarse_step = sectors._TANH_SECTOR_CENTER_LOOKUP_COARSE_STEP
    fine = torch.arange(0.0, limit + 0.5 * step, step, dtype=torch.float64, device=device)
    coarse_count = sectors._TANH_SECTOR_CENTER_LOOKUP_SIZE - fine.numel()
    coarse = limit + coarse_step * torch.arange(
        1, coarse_count + 1, dtype=torch.float64, device=device)
    return torch.cat((fine, coarse))


def main(chunk_size=8192):
    """Compute the first anchor on every grid interval and write the table as float16."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    midpoint = grid(device)
    half_width = midpoint
    grid_midpoint, grid_half_width = torch.meshgrid(
        midpoint, half_width, indexing="ij")
    flat_midpoint = grid_midpoint.reshape(-1)
    flat_half_width = grid_half_width.reshape(-1)
    theta = torch.full_like(flat_midpoint, 0.5)
    active = flat_half_width > 0
    active_indices = active.nonzero(as_tuple=False).flatten()
    for indices in active_indices.split(chunk_size):
        selected_midpoint = flat_midpoint.index_select(0, indices)
        selected_half_width = flat_half_width.index_select(0, indices)
        lower = selected_midpoint - selected_half_width
        upper = selected_midpoint + selected_half_width
        center = sectors.area_first_minimax_tanh_sector_centers(lower, upper, 1).squeeze(-1)
        selected_theta = (
            (center - lower) / (2.0 * selected_half_width)
        ).clamp(0.0, 1.0)
        theta.index_copy_(0, indices, selected_theta)

    table = theta.reshape(midpoint.numel(), half_width.numel())
    table = table.to(device="cpu", dtype=torch.float16).contiguous()
    output = sectors._TANH_SECTOR_CENTER_LOOKUP_ASSET
    output.write_bytes(table.numpy().tobytes(order="C"))
    print(
        f"wrote {output}: shape={tuple(table.shape)}, "
        f"bytes={output.stat().st_size}")


if __name__ == "__main__":
    main()
