"""Differentially private counterfactuals via the functional mechanism.

A from-scratch implementation of Yang, Feng, Zhou, Chen and Hu (2022),
*Differentially Private Counterfactuals via Functional Mechanism*
(arXiv:2208.02878). The authors released no code; this is a reconstruction
from the method description, and the places where it had to make a choice the
paper does not pin down are flagged in the module docstrings.

    from dpc import DPCExplainer
    explainer = DPCExplainer(predict_fn=model.predict_proba, X_train=X,
                             cat_feat=cat, num_feat=num, epsilon=1.0, K=8)
    cf = explainer.explain(x, target_class="other")

Nothing in this package modifies ``nice/``, ``dpnice/`` or ``aia/``; the
explainer exposes NICE's public interface so the existing attacks can drive it
unchanged.

  :mod:`dpc.functional`    Stage A -- the mechanism; the only code that reads D
  :mod:`dpc.autoencoder`   the tied sigmoid autoencoder it fits
  :mod:`dpc.scaling`       the round trip between model space and latent space
  :mod:`dpc.explainer`     Stage B -- the post-processing counterfactual search
  :mod:`dpc.metrics`       Stage C -- Flipping Ratio and Average Distance
"""
from .autoencoder import TiedAutoencoder, sigmoid
from .explainer import DPCExplainer
from .functional import (
    Coefficients, Released, assemble, perturb, prototype_sensitivity, released,
    sensitivity, solve, taylor_coefficients, trust_radius_for,
)
from .metrics import average_distance, flipping_ratio
from .scaling import Scaler

__all__ = [
    "Coefficients",
    "DPCExplainer",
    "Scaler",
    "TiedAutoencoder",
    "average_distance",
    "flipping_ratio",
    "Released",
    "assemble",
    "perturb",
    "prototype_sensitivity",
    "released",
    "sensitivity",
    "sigmoid",
    "solve",
    "taylor_coefficients",
    "trust_radius_for",
]
