"""Статистики измеренного послойного профиля."""
import numpy as np


def describe(d, t=None, tau=0.5):
    d = np.asarray(d, dtype=float)
    if d.ndim != 1 or len(d) < 2 or not np.isfinite(d).all() or np.min(d) < 0:
        raise ValueError("Expected a finite nonnegative profile of length at least two")
    t = np.linspace(0, 1, len(d)) if t is None else np.asarray(t, dtype=float)
    if t.shape != d.shape or not np.isfinite(t).all() or min(t) < 0 or max(t) > 1 or min(np.diff(t)) <= 0:
        raise ValueError("Expected strictly ordered coordinates within [0,1]")
    maximum = max(d)
    if maximum == 0:
        return np.full(6, np.nan)
    p = d / maximum
    p /= p.sum()
    positive = p > 0
    center = p @ t
    return np.array([-p[positive] @ np.log(p[positive]) / np.log(len(p)),
                     np.mean(len(p) * p < tau), np.mean(t[d == maximum]),
                     center, p @ (t - center)**2, np.abs(np.diff(p)).sum()])
