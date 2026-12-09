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
"""BoundTile"""
from torch.nn import Module
from .base import *

class BoundTile(Bound):
    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.use_default_ibp = True
    
    def forward(self, x, repeats):
        return x.repeat(repeats.tolist())

    def bound_backward(self, last_lA, last_uA, *x, **kwargs):
        """Sum dense coefficients over fixed positive, batch-preserving repeats."""
        if self.is_input_perturbed(1):
            raise OperatorCapabilityError(self, 'Tile backward requires fixed repeats')
        repeats = x[1].forward_value.tolist()
        if repeats[0] != 1 or any(repeat <= 0 for repeat in repeats):
            raise OperatorCapabilityError(
                self, 'Tile backward requires positive repeats and a batch repeat of one')

        def _bound_oneside(A):
            if A is None:
                return None
            if not isinstance(A, Tensor):
                raise OperatorCapabilityError(
                    self, 'Tile backward supports dense tensor coefficients')
            # Each output axis contains whole repeated input blocks, giving
            # (spec, repeat_0, input_0, repeat_1, input_1, ...). Sum repeat axes.
            block_shape = [A.shape[0]]
            axes_to_sum = []
            for i, repeat in enumerate(repeats):
                block_shape.extend((repeat, A.size(i + 1) // repeat))
                axes_to_sum.append(2 * i + 1)
            reshaped_A = A.reshape(*block_shape)
            next_A = reshaped_A.sum(dim=axes_to_sum)
            return next_A

        return [(_bound_oneside(last_lA), _bound_oneside(last_uA)), (None, None)], 0, 0

    def bound_forward(self, dim_in, *x):
        assert (x[1].lb == x[1].ub).all(), "repeats should be constant."
        repeats = x[1].lb.tolist()
        assert repeats[0] == 1, "shouldn't repeat on the batch dimension."
        # lb and ub have the same shape as x, so we repeat then with "repeats"
        lb = x[0].lb.repeat(repeats)
        ub = x[0].ub.repeat(repeats)
        # lw and uw have shape (batch_size, input_dim, *shape_of_the_current_layer)
        # so we need to repeat them with "repeats" as well, but we need to
        # insert 1 at the second position to keep the input dimension unchanged.
        repeats.insert(1, 1)
        lw = x[0].lw.repeat(repeats)
        uw = x[0].uw.repeat(repeats)
        return LinearBound(lw, lb, uw, ub)
