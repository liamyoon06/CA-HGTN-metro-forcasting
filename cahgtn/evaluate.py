from __future__ import annotations

import numpy as np
from scipy.stats import nbinom


def ensemble_predictions(seed_preds: list[dict]) -> dict:


    if "mu" in seed_preds[0]:
        mus = np.stack([p["mu"] for p in seed_preds], axis=0)             
        rs = np.stack([p["r"] for p in seed_preds], axis=0)                
        ens_mu = mus.mean(axis=0)

        within_seed_var = (mus + (mus ** 2) / np.clip(rs, 1e-6, None)).mean(axis=0)
        across_seed_var = mus.var(axis=0)
        total_var = within_seed_var + across_seed_var

        excess = total_var - ens_mu
        ens_r = np.where(excess > 1e-6, (ens_mu ** 2) / np.clip(excess, 1e-6, None), 1e6)
        return {"mu": ens_mu, "r": ens_r}
    else:
        preds = np.stack([p["pred"] for p in seed_preds], axis=0)
        return {"pred": preds.mean(axis=0)}


def high_deviation_mask(trues: np.ndarray, naive_preds: np.ndarray, top_fraction: float = 0.2) -> np.ndarray:


    diff = np.abs(trues - naive_preds)
    rel_deviation = diff / (naive_preds + 1.0)
    per_window_deviation = rel_deviation.reshape(rel_deviation.shape[0], -1).mean(axis=1)
    threshold = np.quantile(per_window_deviation, 1 - top_fraction)
    return per_window_deviation >= threshold


def apply_window_mask(preds: dict, trues: np.ndarray, mask: np.ndarray,
                       naive_preds: np.ndarray | None = None):


    if "mu" in preds:
        preds_masked = {"mu": preds["mu"][mask], "r": preds["r"][mask]}
    else:
        preds_masked = {"pred": preds["pred"][mask]}
    trues_masked = trues[mask]
    naive_masked = naive_preds[mask] if naive_preds is not None else None
    return preds_masked, trues_masked, naive_masked


def exclude_stations_mask(num_stations: int, exclude: list) -> np.ndarray:


    mask = np.ones(num_stations, dtype=bool)
    mask[list(exclude)] = False
    return mask


def include_only_stations_mask(num_stations: int, include: list) -> np.ndarray:


    mask = np.zeros(num_stations, dtype=bool)
    mask[list(include)] = True
    return mask


def apply_station_mask(preds: dict, trues: np.ndarray, station_mask: np.ndarray,
                        naive_preds: np.ndarray | None = None):


    if "mu" in preds:
        preds_masked = {"mu": preds["mu"][:, :, station_mask, :], "r": preds["r"][:, :, station_mask, :]}
    else:
        preds_masked = {"pred": preds["pred"][:, :, station_mask, :]}
    trues_masked = trues[:, :, station_mask, :]
    naive_masked = naive_preds[:, :, station_mask, :] if naive_preds is not None else None
    return preds_masked, trues_masked, naive_masked


def point_metrics(pred: np.ndarray, true: np.ndarray, mape_thresh: float = 1.0) -> dict:
    diff = pred - true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mask = np.abs(true) >= mape_thresh
    mape = float(np.mean(np.abs(diff[mask]) / np.abs(true[mask])) * 100) if mask.sum() else float("nan")
    wmape = float(np.sum(np.abs(diff)) / np.sum(np.abs(true)) * 100)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "WMAPE": wmape}


def _nb_scipy_params(mu: np.ndarray, r: np.ndarray):


    p = r / (r + mu + 1e-8)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return r, p


def find_calibration_scale(mu: np.ndarray, r: np.ndarray, true: np.ndarray,
                            target_coverage: float = 0.90, tol: float = 0.002,
                            max_iter: int = 60, c_bounds: tuple = (0.01, 100.0)) -> float:


    level_key = f"coverage@{int(target_coverage * 100)}"
    lo, hi = c_bounds
    cov_lo = nb_calibration(mu, r / lo, true, level=target_coverage)[level_key]
    cov_hi = nb_calibration(mu, r / hi, true, level=target_coverage)[level_key]
    if not (cov_lo <= target_coverage <= cov_hi):
        raise ValueError(
            f"target_coverage={target_coverage} not reachable within c_bounds={c_bounds} "
            f"(coverage ranges [{cov_lo:.3f}, {cov_hi:.3f}] over that range) -- widen c_bounds."
        )
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        cov_mid = nb_calibration(mu, r / mid, true, level=target_coverage)[level_key]
        if abs(cov_mid - target_coverage) < tol:
            return mid
        if cov_mid < target_coverage:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def apply_calibration_scale(r: np.ndarray, c: float) -> np.ndarray:


    return r / c


def nb_calibration(mu: np.ndarray, r: np.ndarray, true: np.ndarray, level: float = 0.9) -> dict:


    n, p = _nb_scipy_params(mu, r)
    alpha = 1 - level
    lo = nbinom.ppf(alpha / 2, n, p)
    hi = nbinom.ppf(1 - alpha / 2, n, p)
    covered = ((true >= lo) & (true <= hi)).mean()
    width_mean = float((hi - lo).mean())

    log_r = np.log(r + 1e-8)
    log_mu = np.log(mu + 1e-8)
    log_r_mu = np.log(r + mu + 1e-8)
    from scipy.special import gammaln
    ll = (gammaln(true + r) - gammaln(r) - gammaln(true + 1)
          + r * (log_r - log_r_mu) + true * (log_mu - log_r_mu))
    return {f"coverage@{int(level*100)}": float(covered), "NB_NLL": float(-ll.mean()),
            f"width@{int(level*100)}": width_mean}


def noise_adjusted_skill_score(pred_mu: np.ndarray, r: np.ndarray, true: np.ndarray,
                                naive_pred: np.ndarray, min_gap: float = 1e-3) -> dict:


    sigma = np.sqrt(pred_mu + (pred_mu ** 2) / np.clip(r, 1e-6, None))
    floor = sigma                                             

    e_model = np.abs(pred_mu - true)
    e_naive = np.abs(naive_pred - true)


    gap_naive = np.clip(e_naive - floor, 0.0, None)
    valid = gap_naive > min_gap


    excess_model = np.clip(e_model[valid] - floor[valid], 0.0, None)
    excess_naive = gap_naive[valid]

    denom = excess_naive.sum()
    nass = float(1.0 - excess_model.sum() / denom) if denom > 0 else float("nan")

    return {
        "NASS": nass,
        "pct_cells_with_headroom": float(valid.mean() * 100),
        "mean_estimated_floor": float(floor.mean()),
        "mean_naive_error": float(e_naive.mean()),
        "mean_model_error": float(e_model.mean()),
    }


def per_horizon_report(preds: dict, trues: np.ndarray, naive_preds: np.ndarray | None = None) -> list[dict]:


    horizon = trues.shape[1]
    reports = []
    is_nb = "mu" in preds
    for h in range(horizon):
        true_h = trues[:, h].reshape(-1)
        if is_nb:
            mu_h = preds["mu"][:, h].reshape(-1)
            r_h = preds["r"][:, h].reshape(-1)
            rep = point_metrics(mu_h, true_h)
            rep.update(nb_calibration(mu_h, r_h, true_h, level=0.9))
            rep.update(nb_calibration(mu_h, r_h, true_h, level=0.5))
            if naive_preds is not None:
                rep.update(noise_adjusted_skill_score(mu_h, r_h, true_h, naive_preds[:, h].reshape(-1)))
        else:
            pred_h = preds["pred"][:, h].reshape(-1)
            rep = point_metrics(pred_h, true_h)
        reports.append(rep)
    return reports


def print_report(city: str, model_name: str, reports: list[dict]):
    labels = ["15min", "30min", "45min", "60min"][: len(reports)]
    print(f"\n=== {city} / {model_name} ===")
    for label, r in zip(labels, reports):
        line = f"  {label:>6}  MAE {r['MAE']:6.2f}  RMSE {r['RMSE']:6.2f}  MAPE {r['MAPE']:6.2f}%  WMAPE {r['WMAPE']:6.2f}%"
        if "NASS" in r:
            line += f"  NASS {r['NASS']:.3f}  cov@90 {r.get('coverage@90', float('nan')):.3f}  cov@50 {r.get('coverage@50', float('nan')):.3f}"
        print(line)


def plot_station_forecast(ens: dict, trues: np.ndarray, station_idx: int, horizon_idx: int = 0,
                           flow_idx: int = 0, station_label: str | None = None,
                           uncertainty_level: float = 0.90, save_path: str | None = None):


    import matplotlib.pyplot as plt

    is_nb = "mu" in ens
    true_series = trues[:, horizon_idx, station_idx, flow_idx]
    x = np.arange(true_series.shape[0])

    fig, ax = plt.subplots(figsize=(11, 4.5))

    if is_nb:
        mu_series = ens["mu"][:, horizon_idx, station_idx, flow_idx]
        r_series = ens["r"][:, horizon_idx, station_idx, flow_idx]
        n_param, p_param = _nb_scipy_params(mu_series, r_series)
        alpha = 1 - uncertainty_level
        lo = nbinom.ppf(alpha / 2, n_param, p_param)
        hi = nbinom.ppf(1 - alpha / 2, n_param, p_param)
        ax.fill_between(x, lo, hi, alpha=0.2, color="tab:blue",
                         label=f"{int(uncertainty_level * 100)}% predictive interval")
        pred_series = mu_series
        pred_label = "Predicted mean ($\\mu$)"
    else:
        pred_series = ens["pred"][:, horizon_idx, station_idx, flow_idx]
        pred_label = "Predicted"

    ax.plot(x, true_series, color="black", linewidth=1.3, label="Actual")
    ax.plot(x, pred_series, color="tab:blue", linewidth=1.3, linestyle="--", label=pred_label)

    mae = float(np.mean(np.abs(pred_series - true_series)))
    flow_name = "Inflow" if flow_idx == 0 else "Outflow"
    horizon_labels = ["15min", "30min", "45min", "60min"]
    horizon_str = horizon_labels[horizon_idx] if horizon_idx < len(horizon_labels) else f"horizon {horizon_idx}"
    label = station_label or f"Station {station_idx}"

    ax.set_title(f"{label} -- {flow_name}, {horizon_str} horizon (MAE={mae:.2f})")
    ax.set_xlabel("Test window index (sequence order, not wall-clock time -- not tracked in this pipeline)")
    ax.set_ylabel("Ridership count")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=120)

    return fig
