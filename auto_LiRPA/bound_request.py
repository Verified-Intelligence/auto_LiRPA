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
"""Prepare and validate bound requests before affine propagation.

Option checks use the requested method and its normalized propagation method.
Graph checks run after input binding and root perturbation initialization,
with current perturbation flags, and before forward coefficient expansion.
The current target's ancestors are shared by query resolution and graph checks.
"""

import numpy as np

from .operators.base import OperatorCapabilityError
from .operators.indexing import BoundGather, BoundGatherElements
from .operators.leaf import BoundInput
from .operators.relu import BoundRelu
from .perturbations import PerturbationLpNorm


def _validate_bound_options(self, requested_method, method, *, return_A,
                            return_generators, needed_A_dict):
    """Validate method/output combinations before runtime inputs are rebound.

    Args:
        requested_method: Lowercase public method name, or None for IBP.
        method: Normalized propagation method used by the bound driver.
        return_A: Whether input-space affine coefficients are requested.
        return_generators: Whether dynamic-forward variables are requested.
        needed_A_dict: Explicit backward queries, or None for the default query.
    """
    if return_A:
        if requested_method is None or requested_method == 'ibp':
            raise NotImplementedError('return_A is not supported by IBP')
        if requested_method in ('dynamic-forward', 'dynamic-forward-optimized',
                                'forward-optimized'):
            raise NotImplementedError(
                f'return_A is not supported by {requested_method}')
        if requested_method == 'forward' and needed_A_dict is not None:
            raise ValueError(
                'needed_A_dict is supported by backward/CROWN modes only; '
                'forward return_A always returns the current bound target '
                'with respect to its perturbed model inputs')
    if return_generators and requested_method not in (
            'dynamic-forward', 'dynamic-forward-optimized'):
        raise NotImplementedError(
            f'return_generators is given by dynamic-forward, not {requested_method}')
    if (return_A and method == 'backward'
            and self.bound_opts['compare_crown_with_ibp']):
        raise NotImplementedError(
            'return_A is incompatible with compare_crown_with_ibp: the '
            'elementwise tighter concrete bounds do not have one '
            'corresponding affine representation')


def _require_box_perturbation(ptb):
    """Require explicit Linf endpoints for dynamic-forward input variables."""
    if (type(ptb) is not PerturbationLpNorm or ptb.norm < np.inf
            or ptb.x_L is None or ptb.x_U is None):
        raise NotImplementedError(
            'For dynamic forward bounds, only Linf (box) perturbations are '
            'supported, and x_L and x_U must be explicitly provided.')


def _validate_network_alpha(activations):
    """Require ReLU parameter banks for network-wide alpha sharing."""
    if any(type(node) is not BoundRelu for node in activations):
        raise NotImplementedError('Network-wide alpha sharing supports ReLU only.')


def _has_active_perturbation(node):
    """Follow value dependencies to an attached perturbation source."""
    pending = [node]
    visited = set()
    while pending:
        current = pending.pop()
        if current in visited or current.blocks_perturbation:
            continue
        visited.add(current)
        if getattr(current, 'perturbation', None) is not None:
            return True
        pending.extend(current.inputs)
    return False


def _validate_same_slope_support(self, ancestors):
    """Require shared-slope support on the current target's nonlinear paths.

    Args:
        ancestors: Nodes in the current bound target's ancestor subgraph.

    Perturbed operators that construct relaxations from input bounds provide
    fixed or optimizable shared slopes. Fixed auxiliary inputs are evaluated
    before querying capabilities such as the exponent-dependent power mode.
    """
    for node in ancestors:
        if not node.perturbed or not node.requires_input_bounds:
            continue
        for input_node in node.inputs:
            if (not input_node.perturbed
                    and input_node.forward_value is None):
                self.get_forward_value(input_node)
        if not self._supports_same_slope(node):
            operator = f'{node.__class__.__name__}({node.name})'
            raise OperatorCapabilityError(
                operator, 'same-slope relaxation is not implemented')


def _preflight_bound_graph(self, final, roots, method, compute_optimized):
    """Validate the initialized request and resolve its coefficient queries.

    Args:
        final: Current bound target, with graph inputs and output shape prepared.
        roots: Graph roots whose perturbations and input intervals are initialized.
        method: Normalized propagation method.
        compute_optimized: Whether this request enters alpha/beta optimization.

    The driver supplies its current output flags and query dictionaries on self.
    This step resolves omitted queries and records target participation. Current
    ancestry stays local; bound_ancestors retains accumulated participation.
    """
    if self.use_forward:
        if self.dim_in == 0:
            raise ValueError('At least one node should have a specified perturbation')
        if self.dynamic:
            for root in roots:
                if getattr(root, 'perturbation', None) is None:
                    continue
                if root.linear.lw.shape[1] != self.dim_in:
                    raise NotImplementedError(
                        'Dynamic forward bound is not supported yet when '
                        'there are multiple perturbed inputs.')
                _require_box_perturbation(root.perturbation)
    if method == 'dynamic-forward-optimized':
        if self.batch_size != 1:
            raise NotImplementedError(
                'dynamic-forward-optimized searches the slopes of one box')
        root = next(r for r in roots
                    if getattr(r, 'perturbation', None) is not None)
        _require_box_perturbation(root.perturbation)

    default_A_query = self.return_A and self.needed_A_dict is None
    validate_same_slope = (
        self.bound_opts['same_slope']
        and (self.use_forward or method in ('forward', 'backward')))
    # Repeated bounds-only calls retain the existing ancestor fast path.
    # Queries share a fresh target-local set, including after input reuse.
    ancestors = (self._ancestors_of(final)
                 if (final.name != self.last_bound_target_name
                     or self.return_generators or default_A_query
                     or validate_same_slope)
                 else None)

    if validate_same_slope:
        _validate_same_slope_support(self, ancestors)

    # Graph-analysis flags also mark plain model inputs as perturbed. Index
    # uncertainty follows attached perturbations along value-dependent paths.
    for node in self.nodes():
        if (isinstance(node, (BoundGather, BoundGatherElements))
                and node.is_input_perturbed(1)
                and _has_active_perturbation(node.inputs[1])):
            if ancestors is None:
                ancestors = self._ancestors_of(final)
            if node in ancestors:
                raise OperatorCapabilityError(
                    node, 'bound propagation requires fixed indices')
    self._update_bound_ancestors(final, ancestors=ancestors)

    if self.needed_generators_dict is None:
        self.needed_generators_dict = (
            {final.name: None} if self.return_generators else {})
    if self.return_generators:
        ancestor_names = {node.name for node in ancestors}
        invalid = set(self.needed_generators_dict) - ancestor_names
        if invalid:
            raise ValueError(
                'Generator requests must name the current bound target '
                f'or its ancestors; invalid nodes: {sorted(invalid)}')
    if default_A_query:
        input_names = [
            root.name for root in roots
            if (type(root) is BoundInput and root.perturbation is not None
                and root in ancestors)
        ]
        self.needed_A_dict = {final.name: input_names} if input_names else {}
    if self.needed_A_dict is None:
        self.needed_A_dict = {}

    if (compute_optimized and method == 'backward'
            and self.bound_opts['optimize_bound_args']['use_shared_alpha'] == 'network'):
        # Sharing constrains every participating optimizable activation,
        # including operators whose same-slope relaxation keeps alpha fixed.
        _validate_network_alpha(
            node for node in self.optimizable_activations
            if (node in self.bound_ancestors and node.perturbed
                and not getattr(node, 'is_linear_op', False)))
