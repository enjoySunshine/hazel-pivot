import numpy as np
from tinygrad import Tensor
from tinygrad.nn.onnx import get_onnx_ops

row = Tensor(np.array([[[1, 2], [2, 3]]], dtype=np.float32))
sheet = Tensor(np.array([[
    [1, 2, 4, 5],
    [2, 3, 5, 6],
    [4, 5, 7, 8],
    [5, 6, 8, 9],
]], dtype=np.float32))
apart = Tensor(np.array([[
    [1, 5],
    [2, 6],
    [3, 7],
    [4, 8],
]], dtype=np.float32))
spread = Tensor(np.array([[[1, 2], [3, 4]]], dtype=np.float32))

def show(name, values):
    print(name, " ".join(f"{float(v):.7f}" for v in np.array(values).reshape(-1)))

def attempt(name, fn):
    try:
        show(name, fn())
    except Exception as e:
        err = str(e).splitlines()
        print(name, type(e).__name__, err[0] if err else "")

attempt("横叠", lambda: row.col2im((1, 3), (1, 2)).numpy())
attempt("方叠", lambda: sheet.col2im((3, 3), (2, 2)).numpy())
attempt("错开", lambda: apart.col2im((2, 4), (2, 2), stride=(2, 2)).numpy())
attempt("膨胀", lambda: spread.col2im((1, 4), (1, 2), dilation=(1, 2)).numpy())

def graded():
    src = Tensor(sheet.numpy())
    out = src.col2im((3, 3), (2, 2))
    out[0, 0, 1, 1].sum().backward()
    return src.grad.numpy()

attempt("梯度", graded)

def fold(cols, image_shape, block_shape, strides=(1, 1), dilations=(1, 1)):
    return get_onnx_ops()["Col2Im"](cols, list(image_shape), list(block_shape), dilations=list(dilations), pads=[0, 0, 0, 0], strides=list(strides)).numpy()

attempt("直方", lambda: fold(sheet, (3, 3), (2, 2)))
attempt("直胀", lambda: fold(spread, (1, 4), (1, 2), dilations=(1, 2)))
