"""Convolve1d graphs for the revision comparison. Shapes match the PR benchmark."""

import numpy as np

import pytensor
import pytensor.tensor as pt
from pytensor.tensor.signal import convolve1d


def inputs(dtype, mode, n=156, k=12, channels=8):
    rng = np.random.default_rng([119, mode == "full"])
    x = rng.normal(size=(channels, n + k - 1)).astype(dtype)
    x[:, : k - 1] = 0
    w = rng.normal(size=(channels, k)).astype(dtype)
    return {"contiguous": (x, w), "strided": (np.asfortranarray(x), w)}


def verify(result, args, mode):
    x, w = (arg.astype(np.float64, copy=False) for arg in args)
    loss, grad = result
    y = np.stack([np.convolve(a, b, mode) for a, b in zip(x, w, strict=True)])
    dw = np.stack(
        [np.convolve(a[::-1], 2 * z, "valid") for a, z in zip(x, y, strict=True)]
    )
    if args[0].dtype == np.float32:
        # A long sum can nearly cancel. Scale the absolute check by the
        # channel's RMS gradient and keep the relative check per element.
        rms = np.sqrt(np.mean(dw**2, axis=1, keepdims=True))
        np.testing.assert_allclose(loss, (y**2).sum(), rtol=1e-5)
        np.testing.assert_allclose(grad / rms, dw / rms, rtol=1e-5, atol=3e-6)
    else:
        np.testing.assert_allclose(loss, (y**2).sum(), rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(grad, dw, rtol=1e-10, atol=1e-10)


def cases(size):
    for dtype, static in [("float64", False), ("float64", True), ("float32", False)]:
        for mode in ("valid", "full"):
            x = pt.matrix("signal", shape=(8, 167 if static else None), dtype=dtype)
            w = pt.matrix("kernel", shape=(8, 12 if static else None), dtype=dtype)
            loss = (convolve1d(x, w, mode=mode) ** 2).sum()
            outputs = [loss, pt.grad(loss, w)]

            def build(x=x, w=w, outputs=outputs):
                return pytensor.function(
                    [x, w], outputs, mode="NUMBA", trust_input=True
                )

            def check(result, args, mode=mode):
                verify(result, args, mode)

            shape = "static" if static else "dynamic"
            yield f"{dtype}/{shape}/{mode}", build, inputs(dtype, mode), check
