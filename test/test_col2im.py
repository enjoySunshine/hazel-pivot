import unittest

from tinygrad import Tensor, dtypes
from tinygrad.nn.onnx import get_onnx_ops

# The seven pages of examples/tack_mark.py, in the required order:
# 横叠, 方叠, 错开, 膨胀, 梯度, 直方 (ONNX entry), 直胀 (ONNX entry).

ROW = [[[1, 2], [2, 3]]]
SHEET = [[
  [1, 2, 4, 5],   # block 1 (top-left)   : 1 2 / 4 5
  [2, 3, 5, 6],   # block 2 (top-right) : 2 3 / 5 6
  [4, 5, 7, 8],   # block 3 (bottom-left)
  [5, 6, 8, 9],   # block 4 (bottom-right)
]]
APART = [[[1, 5], [2, 6], [3, 7], [4, 8]]]
SPREAD = [[[1, 2], [3, 4]]]


def flat(t: Tensor) -> list:
  return [int(round(v)) for v in t.reshape(-1).tolist()]


class TestCol2Im(unittest.TestCase):
  def test_hengdie_horizontal_overlap(self):
    # one row of three, width-2 blocks, stride 1: the middle cell sums 2 + 2 = 4
    out = Tensor(ROW).col2im((1, 3), (1, 2))
    self.assertEqual(flat(out), [1, 4, 3])

  def test_fangdie_square_four_blocks_accumulate(self):
    # four 2x2 blocks on a 3x3 grid, stride 1: overlaps are added, never overwritten
    out = Tensor(SHEET).col2im((3, 3), (2, 2))
    self.assertEqual(flat(out), [1, 4, 3, 8, 20, 12, 7, 16, 9])
    # the center is covered by all four blocks; staying at 5 would mean overwrite, not add
    self.assertEqual(int(out[0, 0, 1, 1].item()), 20)

  def test_cuokai_stride_two_no_overlap(self):
    # two rows of four, stride 2: the two 2x2 blocks do not overlap
    out = Tensor(APART).col2im((2, 4), (2, 2), stride=(2, 2))
    self.assertEqual(flat(out), [1, 2, 5, 6, 3, 4, 7, 8])

  def test_pengzhang_dilation_gap_between_block_cells(self):
    # width-2 block with dilation 2: the two cells of each block are one cell apart
    out = Tensor(SPREAD).col2im((1, 4), (1, 2), dilation=(1, 2))
    self.assertEqual(flat(out), [1, 2, 3, 4])

  def test_tidu_center_gradient_to_the_sixteen_slots(self):
    # back-propagate only the center value 20; gradients ordered by block-internal position
    # then block order (sheet.reshape(-1) layout)
    src = Tensor(SHEET, dtype=dtypes.float32)
    out = src.col2im((3, 3), (2, 2))
    out[0, 0, 1, 1].sum().backward()
    self.assertIsNotNone(src.grad)
    self.assertEqual(
      [int(x) for x in src.grad.reshape(-1).tolist()],
      [0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0],
    )

  def test_zhifang_onnx_col2im_same_fold(self):
    # the same square fold through the ONNX Col2Im entry point
    ops = get_onnx_ops()
    out = ops["Col2Im"](Tensor(SHEET), [3, 3], [2, 2], dilations=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1])
    self.assertEqual(flat(out), [1, 4, 3, 8, 20, 12, 7, 16, 9])

  def test_zhizhang_onnx_col2im_dilated_row(self):
    # the gapped row through the ONNX Col2Im entry point
    ops = get_onnx_ops()
    out = ops["Col2Im"](Tensor(SPREAD), [1, 4], [1, 2], dilations=[1, 2], pads=[0, 0, 0, 0], strides=[1, 1])
    self.assertEqual(flat(out), [1, 2, 3, 4])


if __name__ == "__main__":
  unittest.main()
