import torch

from auto_LiRPA.patches import Patches, patches_to_matrix
from testcase import TestCase, DEFAULT_DEVICE, DEFAULT_DTYPE


DTYPE = DEFAULT_DTYPE
DEVICE = DEFAULT_DEVICE

STRIDE = 2
INSERTED_ZEROS = 1
CARRY_PADDING = (0, 1, 1, 2)
INPUT_SHAPE = (1, 1, 1, 1)


def _make_raw_patches():
    return torch.arange(
        1,
        1 + 1 * 1 * 1 * 1 * 1 * 2 * 4,
        dtype=DTYPE,
        device=DEVICE,
    ).reshape(1, 1, 1, 1, 1, 2, 4)


class TestPatchesSimplifyMonkeypatchRegression(TestCase):
    def __init__(self, methodName="runTest", device=DEFAULT_DEVICE, dtype=DEFAULT_DTYPE):
        super().__init__(methodName, device=device, dtype=dtype)

    def test_carry_case_matches_unsimplified_matrix(self):
        """Simplification preserves coefficients when padding crosses a stride cell."""
        raw_patches = _make_raw_patches()
        baseline = patches_to_matrix(
            raw_patches, INPUT_SHAPE, STRIDE, CARRY_PADDING,
            inserted_zeros=INSERTED_ZEROS)

        fixed = Patches(
            raw_patches.clone(),
            stride=STRIDE,
            padding=CARRY_PADDING,
            inserted_zeros=INSERTED_ZEROS,
            output_padding=0,
            shape=raw_patches.shape,
        ).to_matrix(INPUT_SHAPE)

        self.assertTrue(torch.equal(fixed, baseline))

if __name__ == "__main__":
    testcase = TestPatchesSimplifyMonkeypatchRegression()
    testcase.test_carry_case_matches_unsimplified_matrix()
