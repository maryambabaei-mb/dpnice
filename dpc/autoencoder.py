"""The tied single-hidden-layer sigmoid autoencoder of Yang et al. (2022).

    h = sigma(x W)        encode,  W in R^{d x K}
    x_hat = sigma(h W^T)  decode,  tied weights

There is nothing to train here: ``W`` arrives already fitted from
:func:`dpc.functional.solve`, which minimised the *noisy* surrogate objective.
This class only evaluates the two maps, and exists so that Stage B has a
decoder to differentiate through -- or, here, to probe.
"""
from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    # Split by sign so neither exp overflows on large |z|.
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class TiedAutoencoder:
    """Encoder/decoder pair sharing one weight matrix."""

    def __init__(self, W: np.ndarray):
        self.W = np.asarray(W, dtype=np.float64)
        self.d, self.K = self.W.shape

    def encode(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return sigmoid(X @ self.W)

    def decode(self, H: np.ndarray) -> np.ndarray:
        H = np.atleast_2d(np.asarray(H, dtype=np.float64))
        return sigmoid(H @ self.W.T)

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        return self.decode(self.encode(X))

    def reconstruction_mse(self, X: np.ndarray) -> float:
        """One of the utility curves the paper plots against epsilon."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return float(np.mean((X - self.reconstruct(X)) ** 2))
