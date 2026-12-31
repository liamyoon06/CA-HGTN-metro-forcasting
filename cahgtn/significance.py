from __future__ import annotations

import numpy as np
from scipy import stats


def _aggregate_window_errors(pred: np.ndarray, true: np.ndarray, loss: str = "absolute") -> np.ndarray:


    diff = pred - true
    per_cell = np.abs(diff) if loss == "absolute" else diff ** 2
    return per_cell.reshape(per_cell.shape[0], -1).mean(axis=1)


def diebold_mariano_test(pred_a: np.ndarray, pred_b: np.ndarray, true: np.ndarray,
                          loss: str = "squared", h: int = 1) -> dict:


    e_a = _aggregate_window_errors(pred_a, true, loss)
    e_b = _aggregate_window_errors(pred_b, true, loss)
    d = e_a - e_b
    T = len(d)
    d_bar = float(d.mean())

    gamma0 = float(np.mean((d - d_bar) ** 2))
    var_d = gamma0
    for k in range(1, h):
        gamma_k = float(np.mean((d[k:] - d_bar) * (d[:-k] - d_bar)))
        var_d += 2 * (1 - k / h) * gamma_k                                              
    var_d_bar = var_d / T

    dm_stat = d_bar / np.sqrt(var_d_bar) if var_d_bar > 0 else 0.0


    hln_correction = np.sqrt(max((T + 1 - 2 * h + h * (h - 1) / T) / T, 0.0))
    dm_corrected = dm_stat * hln_correction
    p_value = float(2 * (1 - stats.t.cdf(np.abs(dm_corrected), df=max(T - 1, 1))))

    return {
        "dm_statistic": float(dm_corrected),
        "p_value": p_value,
        "mean_loss_diff": d_bar,
        "n_windows": T,
        "significant_at_0.05": p_value < 0.05,
    }


def wilcoxon_test(pred_a: np.ndarray, pred_b: np.ndarray, true: np.ndarray,
                   loss: str = "absolute") -> dict:


    e_a = _aggregate_window_errors(pred_a, true, loss)
    e_b = _aggregate_window_errors(pred_b, true, loss)
    stat, p_value = stats.wilcoxon(e_a, e_b)
    return {
        "wilcoxon_statistic": float(stat),
        "p_value": float(p_value),
        "significant_at_0.05": bool(p_value < 0.05),
    }


def bootstrap_relative_improvement(pred_new: np.ndarray, pred_baseline: np.ndarray, true: np.ndarray,
                                    loss: str = "absolute", n_bootstrap: int = 5000,
                                    ci: float = 0.95, seed: int = 0) -> dict:


    e_new = _aggregate_window_errors(pred_new, true, loss)
    e_base = _aggregate_window_errors(pred_baseline, true, loss)
    n = len(e_new)
    assert len(e_base) == n, "pred_new and pred_baseline must be evaluated on the same test windows"

    rng = np.random.RandomState(seed)
    improvements = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        mae_new = e_new[idx].mean()
        mae_base = e_base[idx].mean()
        improvements[i] = (mae_base - mae_new) / mae_base * 100.0 if mae_base > 0 else 0.0

    alpha = 1 - ci
    lo, hi = np.percentile(improvements, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    point_estimate = (e_base.mean() - e_new.mean()) / e_base.mean() * 100.0 if e_base.mean() > 0 else 0.0

    return {
        "improvement_pct": float(point_estimate),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci_level": ci,
        "n_windows": n,
        "n_bootstrap": n_bootstrap,
        "significant": bool(lo > 0 or hi < 0),
    }


def compare_variants(preds_a: dict, preds_b: dict, trues: np.ndarray,
                      loss: str = "absolute") -> list[dict]:


    key_a = "mu" if "mu" in preds_a else "pred"
    key_b = "mu" if "mu" in preds_b else "pred"
    horizon = trues.shape[1]
    results = []
    for h_idx in range(horizon):
        pa = preds_a[key_a][:, h_idx]
        pb = preds_b[key_b][:, h_idx]
        t = trues[:, h_idx]
        dm = diebold_mariano_test(pa, pb, t, loss=loss, h=h_idx + 1)
        wx = wilcoxon_test(pa, pb, t, loss=loss)
        results.append({"horizon_step": h_idx + 1, "diebold_mariano": dm, "wilcoxon": wx})
    return results
