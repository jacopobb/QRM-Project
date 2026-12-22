"""Homework 2, Point 1 - diagnostic summary of the conditional models M09-M15 and M20 on all series.
Responsible: member B (reviewer: C). Run after var_garch.py (it only reads its outputs: nothing is re-estimated).

FIGURE figures/GARCH_DIAG_GLOBAL_SUMMARY.png
  panels 1-2: hit rate (share of days with r_t < VaR_t) of M09-M15 and M20 at 5% and at 1% for every series.
              Markers only (the series are categories, not an ordered axis); the grey bar of each series is the
              95% acceptance region of the Kupiec UC test for that series' number of backtest days, i.e. the hit
              rates k/n for which LR_UC(k) <= chi2_1(0.95) [slides 8_qrm_09_14_MC p.89-90].
  panel 3:    Ljung-Box test (10 lags) on the squared standardised residuals z_t^2 of the AR(1)-GJR-GARCH(1,1)
              (Gaussian QML, the model of M09 and M11-M15): did the GARCH capture the volatility clustering?
              [slides 4_qrm_04 p.36-37: Ljung-Box on the (absolute / squared) standardised residuals].
              Two versions, both computed from the outputs of var_garch.py:
                - out-of-sample: z_t = (r_t - mu_t) / sigma_t over the backtest days, with mu_t, sigma_t the one-step
                  forecasts made at t-1 (outputs/params/garch/<series>.csv). The parameters come from past data, so no
                  degrees of freedom are lost, but their estimation error remains: the chi2(10) p-value is approximate;
                - in-sample: residuals of the LAST estimation window (W_ROLL days before the last backtest day) with
                  the parameters estimated on that window (last row of the params file). The parameters are
                  estimated on the same data, so the chi2(10) p-value is only indicative (Li-Mak correction ignored).
FIGURES figures/garch_diag/GARCH_DIAG_<series>.png, one per series (out-of-sample z_t of the backtest days):
  top-left:     returns and the 1% Gaussian band mu_t + sigma_t Phi^-1(0.01) (= M09 VaR 1%): does sigma_t follow the returns?
  top-right:    standardised residuals z_t with +-3 lines (std should be ~1, outliers = tail events)
  bottom-left:  ACF (upper half) and PACF (lower half) of z_t^2, lags 1-20, with the +-1.96/sqrt(n) white-noise band:
                remaining spikes = volatility dynamics not captured by the GJR-GARCH [slides 4_qrm_04 p.36-38]
  bottom-right: GJR-GARCH parameters alpha, gamma, beta and the persistence alpha + gamma/2 + beta over the rolling
                windows (stability of the estimates; persistence < 1 = covariance stationarity [slides 4_qrm_04 p.27])
TABLES tables/garch_diag/D1_hit_rates.csv  (hit rate, number of days, Kupiec band, inside band yes/no)
       tables/garch_diag/D2_ljung_box.csv  (Q statistic and p-value of the two versions, also on z_t and |z_t|)
       tables/garch_diag/D3_garch_health.csv  per series: average parameters, persistence (mean, max, share of days
              at the 0.999 bound), Student-t nu, moments of the out-of-sample z_t, Ljung-Box p-values, extremal index
              theta and tail index xi of the residuals (GEV, GPD), number of missing VaR values, share of days without
              convergence of the MLE, range of mean and variance of the in-sample residuals
       tables/garch_diag/D4_model_selection.csv  AIC / BIC: constant mean vs AR(1), GARCH vs GJR-GARCH, pre-backtest window,
              and joint sign-bias test of Engle and Ng (1993) on the residuals of each model (same test as in Homework 1)

    python garch_diag.py
"""
import os, warnings
from functools import lru_cache
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from settings_hw2 import *
from common import load_returns, load_var, ensure_dirs
import garch_core as gc
import tests_lib as tl

warnings.filterwarnings("ignore")
DIAG_MODELS = ["M09_AG_N", "M10_AG_T", "M11_AG_HS", "M12_AG_CF", "M13_AG_GEV", "M14_AG_GEVT", "M15_AG_GPD", "M20_EWMA"]
MARKERS = ["o", "s", "^", "D", "v", "<", "P", "X"]           # one marker per model
LB_LAGS = 10                                                 # Ljung-Box lags (as in [slides 4_qrm_04 p.38])
ACF_LAGS = 20                                                # lags shown in the ACF / PACF panels
TAB = os.path.join(TABLE_DIR, "garch_diag")
FIG_ASSET = os.path.join(FIG_DIR, "garch_diag")              # one diagnostic figure per series


def ljung_box(x, lags=LB_LAGS):
    """Ljung-Box Q = n(n+2) sum_k rho_k^2 / (n-k) ~ chi2(lags) under no autocorrelation up to `lags`."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x); x = x - x.mean()
    den = x @ x
    rho = np.array([(x[k:] @ x[:-k]) / den for k in range(1, lags + 1)])
    q = n * (n + 2) * np.sum(rho**2 / (n - np.arange(1, lags + 1)))
    return q, stats.chi2.sf(q, lags)


@lru_cache(maxsize=None)                                     # same band for every series with the same n
def kupiec_band(n, a, level=0.05):
    """Hit-rate interval [k_min/n, k_max/n] of the hit counts k NOT rejected by the Kupiec UC test at `level`."""
    crit = stats.chi2.ppf(1 - level, 1)
    ok = [k for k in range(n + 1) if tl.kupiec_uc(np.r_[np.ones(k), np.zeros(n - k)], a)[0] <= crit]
    return min(ok) / n, max(ok) / n


def hit_rates(series, r):
    """TABLE D1: hit rate of every model and series at every alpha, with the Kupiec acceptance band."""
    rows = []
    for s in series:
        d = load_var(s, r)
        for a in ALPHAS:
            for m in DIAG_MODELS:
                c = f"{m}_{a}"
                if c not in d:
                    continue
                ok = d[c].notna() & d.ret.notna()                    # days with a forecast and a realised return
                n = int(ok.sum())
                hr = (d.ret[ok] < d[c][ok]).mean()
                lo, hi = kupiec_band(n, a)
                rows.append({"series": s, "alpha": a, "model": m, "n": n, "hits": int(round(hr * n)), "hit_rate": hr,
                             "kupiec_lo": lo, "kupiec_hi": hi, "inside_band": lo <= hr <= hi})
    return pd.DataFrame(rows)


def lb_table(series, r):
    """TABLE D2: Ljung-Box on z, |z|, z^2, out-of-sample (backtest days) and in-sample (last estimation window)."""
    rows = []
    for s in series:
        par = pd.read_csv(os.path.join(OUT_DIR, "params", "garch", f"{s}.csv"), index_col=0, parse_dates=True)
        x = r[s].dropna()
        z_out = ((x.reindex(par.index) - par["mu"]) / par["sigma"]).values          # out-of-sample residuals
        i = x.index.get_loc(par.index[-1])                                            # last backtest day
        th = par.iloc[-1][[f"N_{p}" for p in gc.PARAM_NAMES]].values.astype(float)     # parameters estimated for that day
        z_in = gc.forecast(th, x.values[i - W_ROLL:i])[0]                              # residuals of that window
        row = {"series": s, "n_out": int(np.isfinite(z_out).sum()), "n_in": len(z_in)}
        for tag, z in (("out", z_out), ("in", z_in)):
            for f, lab in ((lambda v: v, "z"), (np.abs, "absz"), (np.square, "z2")):
                q, p = ljung_box(f(z))
                row[f"LB_{lab}_{tag}_Q"], row[f"LB_{lab}_{tag}_p"] = q, p
        rows.append(row)
    return pd.DataFrame(rows)


def acf(x, lags=ACF_LAGS):
    """Sample autocorrelations rho_1..rho_lags (same estimator as in the Ljung-Box statistic)."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]; x = x - x.mean()
    den = x @ x
    return np.array([(x[k:] @ x[:-k]) / den for k in range(1, lags + 1)])


def pacf(x, lags=ACF_LAGS):
    """Sample partial autocorrelations phi_11..phi_kk by the Durbin-Levinson recursion on the sample ACF
    (Yule-Walker estimates: phi_kk = last coefficient of the AR(k) fitted to the series)."""
    rho = np.r_[1.0, acf(x, lags)]
    phi = np.zeros((lags + 1, lags + 1)); out = np.zeros(lags)
    phi[1, 1] = out[0] = rho[1]
    for k in range(2, lags + 1):
        num = rho[k] - phi[k - 1, 1:k] @ rho[k - 1:0:-1]
        den = 1 - phi[k - 1, 1:k] @ rho[1:k]
        phi[k, k] = num / den
        phi[k, 1:k] = phi[k - 1, 1:k] - phi[k, k] * phi[k - 1, k - 1:0:-1]
        out[k - 1] = phi[k, k]
    return out


def residuals_oos(s, r):
    """Out-of-sample standardised residuals z_t = (r_t - mu_t) / sigma_t of the backtest days and the params file."""
    par = pd.read_csv(os.path.join(OUT_DIR, "params", "garch", f"{s}.csv"), index_col=0, parse_dates=True)
    z = ((r[s].reindex(par.index) - par["mu"]) / par["sigma"]).dropna()
    return z, par


def garch_health(series, r):
    """TABLE D3: estimates and residual diagnostics of the AR(1)-GJR-GARCH(1,1) of every series."""
    rows = []
    for s in series:
        z, par = residuals_oos(s, r)
        pers = par["N_alpha"] + 0.5 * par["N_gamma"] + par["N_beta"]     # persistence of the GJR-GARCH
        var = pd.read_csv(os.path.join(VAR_DIR, "garch", f"{s}.csv"), index_col=0)
        rows.append({"series": s, "alpha": par["N_alpha"].mean(), "gamma": par["N_gamma"].mean(),
                     "beta": par["N_beta"].mean(), "persistence_mean": pers.mean(), "persistence_max": pers.max(),
                     "share_persistence_at_bound": (pers > 0.998).mean(),      # constraint alpha + gamma/2 + beta <= 0.999
                     "t_nu_mean": par["T_nu"].mean(), "z_std": z.std(), "z_skew": stats.skew(z),
                     "z_exkurt": stats.kurtosis(z), "LB_z_p": ljung_box(z)[1], "LB_z2_p": ljung_box(z**2)[1],
                     "theta_mean": par["theta"].mean(), "share_theta_below_0.9": (par["theta"] < 0.9).mean(),
                     "gev_xi_mean": par["gev_xi"].mean(), "gpd_xi_mean": par["gpd_xi"].mean(),
                     "share_not_converged": 1 - (par["N_conv"] & par["T_conv"]).mean(),        # SLSQP flag saved by var_garch.py
                     "zin_mean_absmax": par["z_mean"].abs().max(), "zin_var_min": par["z_var"].min(), "zin_var_max": par["z_var"].max(),   # M09/M12 assume 0 and 1
                     "n_missing_VaR": int(var[[c for c in var.columns if c.startswith("M")]].isna().sum().sum())})
    return pd.DataFrame(rows)


def sign_bias(z):
    """Joint sign and size bias test of Engle and Ng (1993), as in HW1 Section 4.2: z_t^2 on a constant, 1{z_t-1 < 0},
    1{z_t-1 < 0} z_t-1 and 1{z_t-1 >= 0} z_t-1; T R^2 ~ chi2(3) under no remaining asymmetry. Returns the p-value."""
    y, x = z[1:] ** 2, z[:-1]; neg = (x < 0).astype(float)
    X = np.c_[np.ones(len(x)), neg, neg * x, (1 - neg) * x]
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return stats.chi2.sf(len(y) * (1 - e @ e / np.sum((y - y.mean()) ** 2)), 3)


def model_selection(series, r):
    """TABLE D4: AIC / BIC of constant mean vs AR(1) and GARCH vs GJR-GARCH on the window before the backtest (no look-ahead)
    [slides 4_qrm_04 p.38], [slides 5_qrm_03_04_addon p.39-40]."""
    rows = []
    for s in series:
        x = r[s].dropna(); w = x[x.index < BT_START].values[-W_ROLL:]
        for ar in (False, True):
            for gjr in (False, True):
                k = 4 + ar + gjr                             # c, omega, alpha, beta (+ phi) (+ gamma)
                th = gc.fit(w, "normal", gjr=gjr, ar=ar)
                ll = gc.loglik(th, w, "normal")
                rows.append({"series": s, "mean": "AR(1)" if ar else "const", "variance": "GJR" if gjr else "GARCH",
                             "logL": ll, "AIC": 2 * k - 2 * ll, "BIC": k * np.log(len(w) - 1) - 2 * ll,
                             "sign_bias_p": sign_bias(gc.forecast(th, w)[0])})
    return pd.DataFrame(rows)


def _stems(ax, vals, n, title):
    """ACF / PACF panel: one stem per lag and the +-1.96/sqrt(n) band of a white noise."""
    k = np.arange(1, len(vals) + 1); b = 1.96 / np.sqrt(n)
    ax.fill_between([0.5, len(vals) + 0.5], -b, b, color="tab:blue", alpha=0.15, lw=0)
    ax.vlines(k, 0, vals, color="tab:blue", lw=1.2); ax.plot(k, vals, "o", ms=3.5, color="tab:blue")
    ax.axhline(0, color="k", lw=0.7); ax.set_xlim(0.5, len(vals) + 0.5)
    ax.set_xticks(k[(k == 1) | (k % 5 == 0)])                # integer lags: 1, 5, 10, 15, 20
    ax.set_title(title, fontsize=9)


def plot_asset(s, r):
    """FIGURE GARCH_DIAG_<series>: returns vs volatility, residuals, ACF/PACF of z^2, parameter stability."""
    z, par = residuals_oos(s, r)
    ret = r[s].reindex(par.index)
    q, p = ljung_box(z**2)
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(4, 2)                              # top panels 2 rows high, ACF and PACF 1 row each
    ax_r, ax_z = fig.add_subplot(gs[0:2, 0]), fig.add_subplot(gs[0:2, 1])
    ax_acf, ax_pacf, ax_par = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[3, 0]), fig.add_subplot(gs[2:4, 1])
    ax_r.plot(ret.index, ret, color="0.5", alpha=0.6, lw=0.7, label="return (%)")
    ax_r.plot(par.index, par["mu"] + par["sigma"] * stats.norm.ppf(0.01), color="tab:red", lw=0.9,
              label="mu_t + sigma_t Phi^-1(1%)  (= M09 VaR 1%)")
    ax_r.set_title(f"{s} - returns and GJR-GARCH volatility", fontsize=9); ax_r.legend(fontsize=8)
    ax_z.plot(z.index, z, color="navy", lw=0.6)
    for y, c in ((0, "k"), (-3, "tab:red"), (3, "tab:red")):
        ax_z.axhline(y, color=c, ls="-" if y == 0 else "--", lw=0.7)
    ax_z.set_title(f"{s} - out-of-sample z_t (std = {z.std():.2f}, excess kurtosis = {stats.kurtosis(z):.2f})", fontsize=9)
    _stems(ax_acf, acf(z**2), len(z), f"ACF of z_t^2 (Ljung-Box {LB_LAGS} lags: p = {p:.3f})")
    _stems(ax_pacf, pacf(z**2), len(z), "PACF of z_t^2")
    ax_pacf.set_xlabel("lag")
    pers = par["N_alpha"] + 0.5 * par["N_gamma"] + par["N_beta"]
    for c, lab in (("N_beta", "beta"), ("N_gamma", "gamma (leverage)"), ("N_alpha", "alpha")):
        ax_par.plot(par.index, par[c], lw=1, label=lab)
    ax_par.plot(par.index, pers, lw=1, ls="--", color="k", label="persistence alpha + gamma/2 + beta")
    ax_par.set_title(f"{s} - GJR-GARCH parameters over the rolling windows", fontsize=9); ax_par.legend(fontsize=8)
    for ax in (ax_r, ax_z, ax_acf, ax_pacf, ax_par):
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_ASSET, f"GARCH_DIAG_{s}.png"), dpi=130); plt.close(fig)


def plot(hr, lb, series):
    """FIGURE GARCH_DIAG_GLOBAL_SUMMARY."""
    x = np.arange(len(series))
    pos = {s: i for i, s in enumerate(series)}
    off = np.linspace(-0.32, 0.32, len(DIAG_MODELS))           # horizontal jitter: one slot per model
    fig, axes = plt.subplots(3, 1, figsize=(17, 13))
    for ax, a in zip(axes[:2], sorted(ALPHAS, reverse=True)):
        h = hr[hr.alpha == a]
        band = h.groupby("series")[["kupiec_lo", "kupiec_hi"]].first().reindex(series)
        ax.bar(x, 100 * (band.kupiec_hi - band.kupiec_lo), bottom=100 * band.kupiec_lo, width=0.8,
               color="0.88", label="Kupiec 95% acceptance region")                    # per-series band
        ax.axhline(100 * a, color="k", ls="--", lw=1, label=f"target {100 * a:g}%")
        for j, (m, mk) in enumerate(zip(DIAG_MODELS, MARKERS)):
            hm = h[h.model == m]
            ax.scatter([pos[s] + off[j] for s in hm.series], 100 * hm.hit_rate, marker=mk, s=28, label=m, zorder=3)
        ax.set_xticks(x); ax.set_xticklabels(series, rotation=45, ha="right")
        ax.set_ylabel("hit rate (%)"); ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"Hit rate at {100 * a:g}% on all series (models 9-15 and 20); grey = Kupiec 95% acceptance region")
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=False)   # outside: no point hidden
    ax = axes[2]
    lbs = lb.set_index("series").reindex(series)
    ax.scatter(x - 0.12, lbs["LB_z2_out_p"], marker="o", s=40, label="out-of-sample z_t (backtest days)", zorder=3)
    ax.scatter(x + 0.12, lbs["LB_z2_in_p"], marker="s", s=40, label="in-sample z_t (last estimation window)", zorder=3)
    ax.axhline(0.05, color="r", ls="--", lw=1, label="5% level (above = no remaining ARCH effect detected)")
    ax.set_ylim(-0.03, 1.03); ax.set_ylabel("p-value"); ax.grid(axis="y", alpha=0.3)
    ax.set_xticks(x); ax.set_xticklabels(series, rotation=45, ha="right")
    ax.set_title(f"Ljung-Box test on z_t^2 ({LB_LAGS} lags), AR(1)-GJR-GARCH(1,1) Gaussian QML: has the GARCH captured the volatility clustering?")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.005, 1.0), frameon=False)
    fig.suptitle("GARCH diagnostics - conditional models M09-M15, M20")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "GARCH_DIAG_GLOBAL_SUMMARY.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    ensure_dirs(); os.makedirs(TAB, exist_ok=True); os.makedirs(FIG_ASSET, exist_ok=True)
    r = load_returns()
    series = [s for s in list(RIC_TO_NAME.values()) + [EWP, INDEX_NAME]
              if os.path.exists(os.path.join(VAR_DIR, "garch", f"{s}.csv"))]       # series with M09-M15/M20 forecasts
    if not series:                                                                    # nothing to diagnose: say why and stop
        raise SystemExit(f"No file in {os.path.join(VAR_DIR, 'garch')}: run var_garch.py first (and check that it ends without errors).")
    hr = hit_rates(series, r)
    hr.round(5).to_csv(os.path.join(TAB, "D1_hit_rates.csv"), index=False)           # TABLE D1
    lb = lb_table(series, r)
    lb.round(5).to_csv(os.path.join(TAB, "D2_ljung_box.csv"), index=False)           # TABLE D2
    plot(hr, lb, series)                                                              # FIGURE GARCH_DIAG_GLOBAL_SUMMARY
    health = garch_health(series, r)
    health.round(5).to_csv(os.path.join(TAB, "D3_garch_health.csv"), index=False)    # TABLE D3
    model_selection(series, r).round(3).to_csv(os.path.join(TAB, "D4_model_selection.csv"), index=False)   # TABLE D4
    for s in series:
        plot_asset(s, r)                                                              # FIGURES GARCH_DIAG_<series>
    print(hr.pivot_table(index="series", columns=["alpha", "model"], values="hit_rate").mul(100).round(2).to_string())
    print(health.round(3).to_string(index=False))
