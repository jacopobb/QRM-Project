"""Homework 2, Point 3 - 10-day VaR for the EWP and the market index.
Responsible: member B (reviewer: C).
Model: AR(1)-GJR-GARCH(1,1), Gaussian QML, rolling window of W_ROLL days (same as M09/M11).
  FHS 10d : N_SIM paths of 10 days, innovations drawn from the standardised residuals of the window, mean and
            variance updated along each path; VaR = alpha-quantile of the 10-day cumulative log return.
  SRR     : square-root-of-time rule on the 1-day FHS model: VaR_10 = 10 mu_T+1 + sqrt(10) sigma_T+1 q_alpha(Z),
            with q_alpha(Z) the empirical quantile of the standardised residuals (1-day FHS VaR = mu + sigma q_alpha(Z)).
The VaR made at the close of day t-1 covers the 10-day return r_t + ... + r_{t+9}; the last 9 days of the backtest
have no complete 10-day return and are dropped from the evaluation.
10-day windows overlap, so hits and loss differentials are autocorrelated up to lag H-1 = 9 (MA(9) under H0):
  - Diebold-Mariano on all days with a Newey-West (Bartlett) variance with DM_LAGS = 2H = 20 lags. With only H lags the
    Bartlett weight of lag 9 is 1 - 9/11 = 0.18, so the MA(9) long-run variance is underestimated and the test
    over-rejects; TABLE T3.2 shows how the DM statistic changes with the number of lags (0 = no HAC correction);
  - coverage: (i) z-test of H0: E[hit] = alpha on ALL days, with the long-run variance of overlapping hits computed
    UNDER H0 (hit_rate_overlap). A Newey-West variance estimated on a handful of clustered hits is far too small;
    (ii) Kupiec UC and Christoffersen IND/CC on the non-overlapping sub-samples, repeated on all H = 10 possible
    offsets (days o, o+10, o+20, ...; o = 0..9), TABLE T3.3; T3.1 reports offset 0 and the range over the offsets.
    With ~125 non-overlapping 10-day periods only ~1.25 hits are expected at 1%: these tests have very low power
    [slides 8_qrm_09_14_MC p.93].
Losses: the losses of Point 2 (Lopez, quadratic absolute, check/tick) evaluated on the 10-day returns, as the assignment
asks ("use as a baseline the loss functions for the 1-day VaR"). The tick loss is the strictly consistent scoring
function of the quantile (the VaR is elicitable) [slides 8_qrm_09_14_MC p.114-117], [slides QR_2026 p.3-6].
Course references ("[slides X p.N]" = page N of the PDF X in "Market Risk Management slides"):
  - multi-step VaR by FHS: simulate paths r_T+j, cumulate r_T+1:T+h, sample quantile [slides VaR_ES_extra_slides p.1],
    [slides 8_qrm_09_14_MC p.63-66, 69-71]
  - square-root rule VaR_T+h = h mu_T+1 + sqrt(h) sigma_T+1 VaR_Z [slides VaR_ES_extra_slides p.2]; it assumes independent
    returns and does not hold with time dependence [slides 8_qrm_09_14_MC p.51-52, 63]
  - h-day VaR from non-overlapping h-day data [slides 8_qrm_09_14_MC p.17]
  - Lopez loss [slides 8_qrm_09_14_MC p.103], quadratic absolute loss [p.106-107], [slides 9_qrm_06_09_14_MC_addon p.43-47]
  - Diebold-Mariano with robust (HAC) variance [slides Slide_MCS p.3-4]; multiple tests / Bonferroni [p.5]
Outputs:
  outputs/var10/<series>.csv                      10-day returns and the FHS / SRR / 1-day VaR forecasts
  tables/var10/T3.1_var10.csv                     coverage tests, average losses and DM tests (one row per series/alpha/model)
  tables/var10/T3.2_dm_lag_sensitivity.csv        DM statistic and p-value for several Newey-West lag lengths
  tables/var10/T3.3_coverage_offsets.csv          Kupiec / Christoffersen tests on each of the 10 non-overlapping offsets
  figures/F3.1_var10_<series>_<alpha>.png         realised 10-day returns, the two VaR and their violations
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from settings_hw2 import *
from common import load_returns, backtest_dates, ensure_dirs, run_parallel, sample_quantile
import garch_core as gc
import tests_lib as tl

warnings.filterwarnings("ignore")
H, N_SIM = 10, 100000                                        # horizon (days) and number of simulated paths
DM_LAGS = 2 * H                                              # Newey-West lags for overlapping 10-day data (MA(H-1) -> 2H)
LAG_GRID = [0, H - 1, H, 15, 2 * H, 30, 40]                  # lag lengths of the sensitivity table T3.2
MODELS10 = (("FHS10", "FHS 10-day"), ("SRR10", "square-root rule: 10 mu + sqrt(10) sigma q(Z)"))
LOSSES = ("lopez", "qa", "tick")
OUT = os.path.join(OUT_DIR, "var10")                         # 10-day forecasts
TAB = os.path.join(TABLE_DIR, "var10")


def run_series(name):
    """10-day FHS VaR, 1-day FHS VaR and square-root-rule VaR for every backtest day."""
    t0 = time.time()
    r = load_returns()[name].dropna()
    dates = backtest_dates(r.to_frame())
    pos = r.index.get_indexer(dates)
    if pos[0] < W_ROLL:                                      # the first rolling window must be complete (same check as var_iid.py)
        raise ValueError(f"{name}: not enough history before {BT_START} for a {W_ROLL}-day window")
    x = r.values
    rows, th = [], None
    for k, i in enumerate(pos):
        w = x[i - W_ROLL:i]                                  # rolling window before day t
        if k % REFIT == 0:
            th = gc.fit(w, "normal", th)                     # Gaussian QML
        z, mu, sig = gc.forecast(th, w)                      # standardised residuals = pool of the bootstrap; mu_T+1, sigma_T+1
        rng = np.random.default_rng([SEED, k])               # reproducible draws for day k
        s10 = gc.simulate_paths(th, w, z, H, N_SIM, rng)     # simulated cumulated 10-day returns [slides VaR_ES_extra_slides p.1]
        row = {"R10": x[i:i + H].sum() if i + H <= len(x) else np.nan}   # realised 10-day return r_t + ... + r_{t+9}
        for a in ALPHAS:
            qz = sample_quantile(z, a)                       # VaR_Z: empirical quantile of the residuals (FHS)
            row[f"FHS10_{a}"] = sample_quantile(s10, a)      # 10-day FHS VaR: sample quantile of the paths [p.1]
            row[f"VaR1_{a}"] = mu + sig * qz                 # 1-day FHS VaR = mu_T+1 + sigma_T+1 VaR_Z [p.2]
            row[f"SRR10_{a}"] = H * mu + np.sqrt(H) * sig * qz   # square-root rule h mu + sqrt(h) sigma VaR_Z [p.2]
        rows.append(row)
    d = pd.DataFrame(rows, index=pd.Index(dates, name="Date"))
    d = d[d.index <= BT_END]
    d.loc[d.index > dates[-H], "R10"] = np.nan                   # 10-day return not complete inside the sample
    os.makedirs(OUT, exist_ok=True); d.to_csv(os.path.join(OUT, f"{name}.csv"))
    print(f"  {name:16s} done in {time.time() - t0:6.1f}s", flush=True)
    return name


# ------------------------------------------------------------------ tests for overlapping 10-day hits
def overlap_factor(a, h=H):
    """Variance inflation of the mean hit due to the overlap: 1 + 2 sum_{k<h} rho_k. Two h-day returns k days apart share
    h-k days, so under H0 (serially uncorrelated daily returns) their correlation is 1 - k/h; rho_k = correlation of the
    two hits, from the bivariate Normal probability below the alpha-quantile (reference case, no estimation on the few observed hits)."""
    q = stats.norm.ppf(a)
    x = np.linspace(q - 12, q, 20001); fx = stats.norm.pdf(x)   # P(X < q, Y < q) = integral of phi(x) Phi((q - rho x)/sqrt(1-rho^2))
    p11 = []
    for k in range(1, h):
        rho = 1 - k / h
        y = fx * stats.norm.cdf((q - rho * x) / np.sqrt(1 - rho**2))
        p11.append(float(np.sum((y[1:] + y[:-1]) / 2) * (x[1] - x[0])))   # trapezoidal rule
    return 1 + 2 * sum((p - a**2) / (a * (1 - a)) for p in p11)


OVERLAP = {a: overlap_factor(a) for a in ALPHAS}             # about 4.2 at 1% and 5.5 at 5% for h = 10


def hit_rate_overlap(I, a):
    """z-test of H0: E[I_t] = alpha on ALL (overlapping) days: z = (hit rate - alpha) / sqrt(OVERLAP alpha (1-alpha) / n).
    The variance is the one implied by H0, as in the binomial score test [slides 8_qrm_09_14_MC p.112], times the overlap
    factor; it is defined also with zero hits. Returns (z statistic, two-sided p-value)."""
    I = np.asarray(I, float)
    z = (I.mean() - a) / np.sqrt(OVERLAP[a] * a * (1 - a) / len(I))
    return z, 2 * stats.norm.sf(abs(z))


def offset_tests(I, a):
    """Kupiec UC, Christoffersen IND and CC on each of the H non-overlapping sub-samples I[o::H], o = 0..H-1.
    [slides 8_qrm_09_14_MC p.17]: h-day backtests on non-overlapping data; [p.89-93]: UC, IND, CC."""
    rows = []
    for o in range(H):
        Io = np.asarray(I[o::H])
        uc, ind, cc = tl.kupiec_uc(Io, a), tl.christoffersen_ind(Io), tl.christoffersen_cc(Io, a)
        rows.append({"offset": o, "n": len(Io), "hits": int(Io.sum()), "hit_rate": Io.mean(),
                     "UC_p": uc[1], "IND_p": ind[1], "CC_p": cc[1]})
    return pd.DataFrame(rows)


def plot_f31(name, d, a):
    """FIGURE F3.1: realised 10-day returns, FHS and SRR VaR; violations of each model shown with distinct markers
    on the returns AND as two separate tick strips below the plot (so that no violation hides another one)."""
    fig, (ax, axt) = plt.subplots(2, 1, figsize=(13, 5.2), sharex=True, gridspec_kw={"height_ratios": [4, 1]})
    ax.bar(d.index, d.R10, width=1.5, color="0.75", label="realised 10-day return")
    styles = {"FHS10": dict(marker="o", s=42, facecolors="none", linewidths=1.1, zorder=4),   # large hollow circle
              "SRR10": dict(marker="x", s=14, linewidths=1.0, zorder=5)}                     # small cross, drawn on top
    for row, (m, lab) in enumerate(MODELS10):
        v = d[f"{m}_{a}"]
        line, = ax.plot(d.index, v, lw=1, label=lab)
        hit = (d.R10 < v).values
        col = line.get_color()
        kw = dict(styles[m]); kw["edgecolors" if m == "FHS10" else "color"] = col
        ax.scatter(d.index[hit], d.R10[hit], label=f"{m[:3]} violation", **kw)               # violations on the returns
        y = 1 - row                                                                            # FHS on top, SRR below
        axt.scatter(d.index[hit], np.full(hit.sum(), y), marker="|", s=90, color=col)          # tick strip of this model
        axt.text(1.002, y, f"{m[:3]}: {hit.sum()} hits", transform=axt.get_yaxis_transform(), va="center", fontsize=8, color=col)
    ax.legend(fontsize=8, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)   # above the axes: no data hidden
    ax.set_ylabel("%")
    fig.suptitle(f"Fig F3.1 - {name}: 10-day VaR {int(a * 100)}%, FHS vs square-root rule "
                 f"(hollow circles = FHS violations, crosses = SRR violations)", fontsize=11)
    axt.set_ylim(-0.7, 1.7); axt.set_yticks([1, 0]); axt.set_yticklabels(["FHS", "SRR"], fontsize=8)
    axt.set_title("violation days (overlapping 10-day windows: hits come in runs by construction)", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, f"F3.1_var10_{name}_{a}.png"), dpi=150); plt.close(fig)


def evaluate(name):
    """TABLES T3.1, T3.2, T3.3 rows and FIGURE F3.1 for one series."""
    d = pd.read_csv(os.path.join(OUT, f"{name}.csv"), index_col=0, parse_dates=True).dropna(subset=["R10"])
    rows, sens, offs = [], [], []
    for a in ALPHAS:
        R = d.R10.values                                     # realised 10-day returns
        L = {}
        for m, _ in MODELS10:
            v = d[f"{m}_{a}"].values
            I = (R < v).astype(int)                          # 10-day hits (overlapping)
            z_ov, p_ov = hit_rate_overlap(I, a)              # (i) all days, overlap-corrected variance under H0
            ot = offset_tests(I, a)                          # (ii) the 10 non-overlapping sub-samples
            offs.append(ot.assign(series=name, alpha=a, model=m))
            o0 = ot.iloc[0]                                  # offset 0 (days 0, 10, 20, ...), as in the previous version
            L[m] = {"lopez": tl.lopez_loss(R, v), "qa": tl.qa_loss(R, v), "tick": tl.tick_loss(R, v, a)}   # 1-day losses applied to 10-day returns
            rows.append({"series": name, "alpha": a, "model": m, "n": len(I), "hit_rate": I.mean(),
                         "hitrate_overlap_z": z_ov, "hitrate_overlap_p": p_ov, "DM_HAC_lags": DM_LAGS,
                         "n_nonoverlap": int(o0.n), "hits_nonoverlap": int(o0.hits),
                         "UC_p_nonoverlap": o0.UC_p, "CC_p_nonoverlap": o0.CC_p,     # offset 0 [slides 8_qrm_09_14_MC p.17]
                         "UC_p_offsets_min": ot.UC_p.min(), "UC_p_offsets_median": ot.UC_p.median(),
                         "UC_p_offsets_max": ot.UC_p.max(), "UC_offsets_reject_5pct": int((ot.UC_p < 0.05).sum()),
                         "CC_p_offsets_min": ot.CC_p.min(), "CC_p_offsets_median": ot.CC_p.median(),
                         "CC_p_offsets_max": ot.CC_p.max(), "CC_offsets_reject_5pct": int((ot.CC_p < 0.05).sum()),
                         "avg_VaR": v.mean(),
                         "lopez_loss": L[m]["lopez"].mean(), "qa_loss": L[m]["qa"].mean(), "tick_loss": L[m]["tick"].mean()})
        for lname in LOSSES:
            s, p = tl.diebold_mariano(L["FHS10"][lname], L["SRR10"][lname], DM_LAGS)     # all days, HAC with 2H lags
            nd = [tl.diebold_mariano(L["FHS10"][lname][o::H], L["SRR10"][lname][o::H]) for o in range(H)]   # the 10 non-overlapping offsets
            s2, p2 = np.nanmedian([x[0] for x in nd]), np.nanmedian([x[1] for x in nd])   # median: one offset with 0-1 hits is degenerate
            rows[-1][f"DM_{lname}_FHS_vs_SRR"] = s; rows[-1][f"DM_{lname}_p"] = p          # stat < 0: FHS better
            rows[-1][f"DM_{lname}_nonoverlap"] = s2; rows[-1][f"DM_{lname}_nonoverlap_p"] = p2
            rows[-1][f"DM_{lname}_offsets_reject_5pct"] = int(sum(x[1] < 0.05 for x in nd))
            for lag in LAG_GRID:                                                          # TABLE T3.2: lag sensitivity
                sl, pl = tl.diebold_mariano(L["FHS10"][lname], L["SRR10"][lname], lag)
                sens.append({"series": name, "alpha": a, "loss": lname, "NW_lags": lag, "DM_FHS_vs_SRR": sl, "p": pl})
        plot_f31(name, d, a)                                                              # FIGURE F3.1
    return rows, sens, offs


if __name__ == "__main__":
    ensure_dirs(); os.makedirs(TAB, exist_ok=True)
    r = load_returns()
    series = sys.argv[1:] or [s for s in (EWP, INDEX_NAME) if s in r.columns]   # EWP and market index only
    print(f"var_10d: {series}, {N_SIM} paths of {H} days")
    run_parallel(run_series, series)
    res = [evaluate(s) for s in series]
    tab = pd.DataFrame([row for rows, _, _ in res for row in rows])
    tab.round(5).to_csv(os.path.join(TAB, "T3.1_var10.csv"), index=False)                 # TABLE T3.1
    sens = pd.DataFrame([row for _, s, _ in res for row in s])
    sens.round(5).to_csv(os.path.join(TAB, "T3.2_dm_lag_sensitivity.csv"), index=False)   # TABLE T3.2
    offs = pd.concat([o for _, _, os_ in res for o in os_], ignore_index=True)
    offs = offs[["series", "alpha", "model", "offset", "n", "hits", "hit_rate", "UC_p", "IND_p", "CC_p"]]
    offs.round(5).to_csv(os.path.join(TAB, "T3.3_coverage_offsets.csv"), index=False)    # TABLE T3.3
    print(tab.round(4).to_string())
    print(sens.pivot_table(index=["series", "alpha", "loss"], columns="NW_lags", values="DM_FHS_vs_SRR").round(2).to_string())
