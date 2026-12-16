"""Experiment 1, step 5: chapter figures and results table from the CSVs of e1_03 and e1_04.

Reads results/exp1/{summary,scaling,accuracy_summary}.csv (nothing is re-run). Cost values are
the MEDIAN of the 3 outer repeats by default (--stat mean reproduces the old behaviour).
Writes:
  fig2_energy_accuracy.png/.pdf   Fig. 2: NET energy per ranking at the largest n vs test R^2, sized for
                                  Springer (119 mm wide, lettering >= 6 pt)
                                  (top-k, each dataset's primary model); panels a genomics,
                                  b macroeconomics, c materials; Pareto front, all-features and
                                  random-k reference lines
  fig_scaling.png/.pdf            runtime (or energy) per ranking vs n, log-log, one panel per
                                  domain; naive dCor dashed in the dCor colour (same statistic)
  table_exp1.csv / table_exp1.md  per dataset x measure: energy, net-energy ratio to xi_n, runtime,
                                  runtime and energy exponents, peak memory, R^2 (mean +- SD),
                                  Jaccard; in the .md, best is **bold** and second-best underlined

  python e1_05_figures.py                 # energy on the x-axis, medians (default)
  python e1_05_figures.py --x runtime     # runtime instead (e.g. when CodeCarbon ran in cpu_load)
  python e1_05_figures.py --stat mean     # old behaviour: means over repeats
"""
from __future__ import annotations
import os as _os, pathlib as _pl
_os.chdir(_pl.Path(__file__).resolve().parent)  # all paths in configs and defaults are relative to the repo root

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["tcga", "fredmd", "supercond"]
TITLES = {"tcga": "Genomics (TCGA)", "fredmd": "Macroeconomics (FRED-MD)",
          "supercond": "Materials (superconductivity)"}
MEASURES = ["xi", "dcor", "mi", "mic"]
LABELS = {"xi": r"$\xi_n$", "dcor": "dCor", "dcor_naive": "dCor (naive)", "mi": "MI", "mic": "MIC"}
# reference categorical palette, fixed order, validated (light); markers carry identity too
COLOR = {"xi": "#2a78d6", "dcor": "#eb6834", "mi": "#1baf7a", "mic": "#eda100"}
MARKER = {"xi": "o", "dcor": "s", "mi": "^", "mic": "D"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
STAT = "median"  # set in main()


def c(metric: str) -> str:
    return f"{metric}_{STAT}"


def _style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=6.5, length=2.5, width=0.5)


def fig2(summ, acc, out, xvar, k):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    xcol = c("net_energy_per_ranking_j") if xvar == "energy" else c("runtime_s")
    xlab = "net energy (J)" if xvar == "energy" else "runtime (s)"   # per ranking, log scale: stated in the caption
    dsets = [d for d in ORDER if d in set(acc["dataset"])]
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(dsets), figsize=(119 / 25.4, 2.7), squeeze=False)   # Springer: 119 mm
    for ax, letter, ds in zip(axes[0], "abc", dsets):
        a = acc[(acc["dataset"] == ds) & acc["primary"]]
        model = a["model"].iloc[0]
        e = summ[summ["dataset"] == ds]
        nmax = e["n"].max()
        pts = []
        for m in MEASURES:
            em = e[(e["measure"] == m) & (e["n"] == nmax)]
            am = a[(a["method"] == m) & (a["k"] == k)]
            if em.empty or am.empty:
                continue
            pts.append((m, float(em[xcol].iloc[0]), float(am["score_mean"].iloc[0]), float(am["score_std"].iloc[0])))
        for m, x, y, sd in pts:
            ax.errorbar(x, y, yerr=sd, fmt=MARKER[m], color=COLOR[m], ms=5, mec="white", mew=0.8,
                        elinewidth=0.9, capsize=2, zorder=3)
        front, best = [], -np.inf
        for m, x, y, _ in sorted(pts, key=lambda t: t[1]):
            if y > best:
                front.append((x, y)); best = y
        if len(front) > 1:
            fx, fy = zip(*front)
            ax.step(fx, fy, where="post", color=MUTED, lw=0.8, ls="--", zorder=2)
        allf = a[a["method"] == "all_features"]["score_mean"]
        rnd = a[(a["method"] == "random_k") & (a["k"] == k)]["score_mean"]
        if len(allf):
            ax.axhline(float(allf.iloc[0]), color=MUTED, lw=0.8, ls=":", zorder=1)
        if len(rnd):
            ax.axhline(float(rnd.iloc[0]), color=MUTED, lw=0.8, ls="-.", zorder=1)
        ax.set_xscale("log")
        ax.set_title(f"$\\bf{{{letter}}}$  {TITLES[ds].split(' (')[0]}", loc="left", fontsize=7, color=INK, pad=11)
        ax.set_xlabel(xlab, fontsize=6.5, color=INK)
        ax.text(0.0, 1.01, f"$n$ = {nmax:,}; {'ridge' if model == 'ridge' else 'boosting'}",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=6, color=MUTED)
        _style(ax)
    axes[0][0].set_ylabel(f"test $R^2$ (top {k} features)", fontsize=6.5, color=INK)
    handles = [Line2D([], [], marker=MARKER[m], color=COLOR[m], ls="", ms=5, mec="white", label=LABELS[m])
               for m in MEASURES]
    handles += [Line2D([], [], color=MUTED, ls="--", lw=0.8, label="Pareto front"),
                Line2D([], [], color=MUTED, ls=":", lw=0.8, label="all features"),
                Line2D([], [], color=MUTED, ls="-.", lw=0.8, label=f"{k} random features")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, -0.01), handlelength=2.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.15, 1, 1), w_pad=0.6)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig2_energy_accuracy.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def fig_scaling(summ, out, yvar):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    ycol = c("net_energy_per_ranking_j") if yvar == "energy" else c("runtime_s")
    ylab = "net energy per ranking (J)" if yvar == "energy" else "runtime per ranking (s)"
    dsets = [d for d in ORDER if d in set(summ["dataset"])]
    fig, axes = plt.subplots(1, len(dsets), figsize=(10.5, 3.2), squeeze=False)
    for ax, letter, ds in zip(axes[0], "abc", dsets):
        e = summ[summ["dataset"] == ds]
        for m in MEASURES + ["dcor_naive"]:
            em = e[e["measure"] == m].sort_values("n")
            if em.empty:
                continue
            base = "dcor" if m == "dcor_naive" else m
            ax.plot(em["n"], em[ycol], color=COLOR[base], ls="--" if m == "dcor_naive" else "-", lw=1.6,
                    marker=MARKER[base], ms=5, mfc="white" if m == "dcor_naive" else COLOR[base],
                    mec=COLOR[base], zorder=3)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{letter}  {TITLES[ds]}", loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel("sample size n (log scale)", fontsize=8.5, color=INK)
        _style(ax)
    axes[0][0].set_ylabel(f"{ylab}, log scale", fontsize=8.5, color=INK)
    handles = [Line2D([], [], color=COLOR[m], marker=MARKER[m], ms=5, lw=1.6, label=LABELS[m]) for m in MEASURES]
    handles.insert(2, Line2D([], [], color=COLOR["dcor"], marker="s", mfc="white", ms=5, lw=1.6, ls="--",
                             label="dCor (naive)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_scaling.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def table(summ, scal, acc, out, k):
    has_net = c("net_energy_per_ranking_j") in summ.columns
    rows = []
    for ds in [d for d in ORDER if d in set(summ["dataset"])]:
        e = summ[summ["dataset"] == ds]
        a = acc[(acc["dataset"] == ds) & acc["primary"] & (acc["k"] == k)]
        for m in MEASURES + ["dcor_naive"]:
            em = e[e["measure"] == m]
            if em.empty:
                continue
            n_at = em["n"].max()  # naive dCor stops at a smaller n; compared with xi_n at that n
            r = em[em["n"] == n_at].iloc[0]
            xr = e[(e["measure"] == "xi") & (e["n"] == n_at)]
            xi_ref = xr.iloc[0] if len(xr) else None
            sc = scal[(scal["dataset"] == ds) & (scal["measure"] == m)]
            am = a[a["method"] == m]

            def ratio(col):
                if xi_ref is None or col not in r.index or not xi_ref[col] > 0:
                    return np.nan
                return r[col] / xi_ref[col]

            def sval(col):
                return float(sc[col].iloc[0]) if len(sc) and col in sc.columns else np.nan

            def aval(col):
                return float(am[col].iloc[0]) if len(am) else np.nan

            rows.append({
                "dataset": ds, "measure": m, "n": int(n_at), "stat": STAT,
                "runtime_s": r[c("runtime_s")],
                "runtime_min": r.get("runtime_s_min", np.nan), "runtime_max": r.get("runtime_s_max", np.nan),
                "energy_j": r[c("energy_per_ranking_j")],
                "net_energy_j": r[c("net_energy_per_ranking_j")] if has_net else np.nan,
                "runtime_ratio_to_xi": ratio(c("runtime_s")),
                "energy_ratio_to_xi": ratio(c("energy_per_ranking_j")),
                "net_energy_ratio_to_xi": ratio(c("net_energy_per_ranking_j")) if has_net else np.nan,
                "runtime_exponent": sval("runtime_exponent"),
                "energy_exponent": sval("energy_exponent"),
                "net_energy_exponent": sval("net_energy_exponent"),
                "peak_mem_mb": r[c("peak_mem_mb")],
                f"r2_top{k}": aval("score_mean"),
                f"r2_top{k}_sd": aval("score_std"),
                f"jaccard_top{k}": aval("stability_jaccard"),
            })
    t = pd.DataFrame(rows)
    t.to_csv(out / "table_exp1.csv", index=False)

    # markdown: best **bold**, second-best <u>underlined</u>, per dataset among the four core measures
    def top2(vals, higher_better):
        return sorted({v for v in vals if pd.notna(v)}, reverse=higher_better)[:2]

    def fmt(v, best, f):
        if pd.isna(v):
            return "–"
        s = f.format(v)
        if best and v == best[0]:
            return f"**{s}**"
        if len(best) > 1 and v == best[1]:
            return f"<u>{s}</u>"
        return s

    rcol = "net_energy_ratio_to_xi" if has_net and t["net_energy_ratio_to_xi"].notna().any() else "energy_ratio_to_xi"
    rlab = "× ξₙ (net E)" if rcol.startswith("net") else "× ξₙ (E)"
    lines = [f"| Dataset | Measure | n | Energy (J) | {rlab} | Time (s) | Exp. t | Exp. E | Peak MB | "
             f"R² top-{k} | Jaccard |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds, g in t.groupby("dataset", sort=False):
        core = g[g["measure"].isin(MEASURES)]
        b_e = top2(core["energy_j"], False)
        b_t = top2(core["runtime_s"], False)
        b_r = top2(core[f"r2_top{k}"], True)
        b_j = top2(core[f"jaccard_top{k}"], True)
        for _, r in g.iterrows():
            cr = r["measure"] in MEASURES
            name = LABELS[r["measure"]].replace("$", "").replace(chr(92) + "xi_n", "ξₙ")
            r2 = "–" if pd.isna(r[f"r2_top{k}"]) else \
                fmt(r[f"r2_top{k}"], b_r, "{:.3f}") + f" ± {r[f'r2_top{k}_sd']:.3f}"
            lines.append(" | ".join([
                f"| {TITLES[ds]}", name, f"{r['n']:,}",
                fmt(r["energy_j"], b_e if cr else [], "{:.3g}"),
                fmt(r[rcol], [], "{:.3g}"),
                fmt(r["runtime_s"], b_t if cr else [], "{:.3g}"),
                fmt(r["runtime_exponent"], [], "{:.2f}"),
                fmt(r["energy_exponent"], [], "{:.2f}"),
                fmt(r["peak_mem_mb"], [], "{:.3g}"),
                r2,
                fmt(r[f"jaccard_top{k}"], b_j if cr else [], "{:.2f}"),
            ]) + " |")
    lines.append("")
    lines.append(f"Cost columns: {STAT} of the outer repeats at the largest n per measure "
                 f"(naive dCor at its own largest n, ratio to ξₙ at that n). "
                 f"R² is mean ± SD over the evaluation repeats (e1_04).")
    (out / "table_exp1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return t


def main():
    global STAT
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/exp1")
    ap.add_argument("--x", choices=["energy", "runtime"], default="energy",
                    help="cost axis for Fig. 2 and the scaling figure")
    ap.add_argument("--stat", choices=["median", "mean"], default="median",
                    help="centre over the outer repeats for all cost columns")
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    STAT = a.stat
    out = Path(a.results)
    summ = pd.read_csv(out / "summary.csv")
    if c("runtime_s") not in summ.columns:
        raise SystemExit(f"summary.csv has no {STAT} columns; re-run e1_03_summarise.py --from-cells first")
    scal = pd.read_csv(out / "scaling.csv")
    acc = pd.read_csv(out / "accuracy_summary.csv")
    acc["primary"] = acc["primary"].astype(str).str.lower().eq("true")
    fig2(summ, acc, out, a.x, a.k)
    fig_scaling(summ, out, a.x)
    t = table(summ, scal, acc, out, a.k)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"-> {out}/fig2_energy_accuracy.(png|pdf), fig_scaling.(png|pdf), table_exp1.(csv|md)  [{STAT}]")


if __name__ == "__main__":
    main()
