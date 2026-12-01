"""Back off a residual tree towards its saved anchor trunk outside the fit's sensor range."""
import numpy as np


def distance(fixed, x, regime):
    z = np.abs((x - fixed["tree_zmean"][regime]) / fixed["tree_zscale"][regime])
    n = min(3, z.shape[-1])
    return np.partition(z, -n, axis=-1)[..., -n:].mean(axis=-1)


def anchor_weight(fixed, spec, x, regime):
    return np.clip(distance(fixed, x, regime) / spec["support_limit"] - 1.0, 0.0, 1.0)


def guarded(fixed, spec, x, regime, full, anchor):
    weight = anchor_weight(fixed, spec, x, regime)
    if spec.get("cap") is not None:
        anchor = np.minimum(anchor, fixed["tree_cap"][regime])
    # Both endpoints respect the output bounds. Interpolate in the same
    # nonnegative target space used by the public predictor.
    nonnegative = np.maximum(full, spec["zero_units"])
    blended = nonnegative + weight * (anchor - nonnegative)
    return np.where(weight == 0, full, np.where(weight == 1, anchor, blended))
