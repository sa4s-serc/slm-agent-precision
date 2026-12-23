"""
paper_figures.py
================
Figures of the paper, drawn from the analysis outputs (run
precision_equivalence.py, failure_analysis.py and energy_tradeoffs.py first).

One visual language throughout: precision is always blue circle (16-bit),
green square (8-bit) or amber triangle (4-bit), the colours defined in the
paper's preamble. Sizes match the IEEE column (3.5 in) and text (7.16 in)
widths, so text prints at its nominal size. The font is Source Sans 3 (free,
https://github.com/adobe-fonts/source-sans), with Arial as the fallback.

Outputs: docs/paper_figures/{fig_rq1,fig_rq2,fig_rq3,fig_tradeoff}.{pdf,png}
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STATS = Path(__file__).resolve().parent / "output"
OUT = ROOT / "docs" / "paper_figures"
COLUMN, TEXT = 3.5, 7.16

INK, MUTED, GRID = "#222222", "#5F5F5F", "#E3E3E3"
QUANTS = ["bf16", "q8_0", "q4_k_m"]
COLOR = {"bf16": "#185FA5", "q8_0": "#1D9E75", "q4_k_m": "#BA7517"}
MARK = {"bf16": "o", "q8_0": "s", "q4_k_m": "^"}
SIZE = {"bf16": 5.6, "q8_0": 5.2, "q4_k_m": 6.2}
BITS = {"bf16": "16-bit", "q8_0": "8-bit", "q4_k_m": "4-bit"}
MODELS = {("qwen3", "4B"): "Qwen3-4B", ("qwen3", "8B"): "Qwen3-8B",
          ("ministral3", "8B"): "Ministral3-8B", ("ministral3", "3B"): "Ministral3-3B",
          ("deepseek-r1-qwen", "7B"): "DeepSeek-R1-7B",
          ("deepseek-r1-qwen", "1.5B"): "DeepSeek-R1-1.5B"}
DOMAINS = {"webshop": "WebShop", "dbbench": "DB", "os": "OS", "alfworld": "ALFWorld"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Source Sans 3", "Arial", "DejaVu Sans"],
    "font.size": 8.3, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 8.3, "xtick.labelsize": 7.8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.edgecolor": "#9A9A9A", "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "legend.labelspacing": 0.05, "axes.titlepad": 3, "axes.labelpad": 2, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


def point(ax, x, y, q, **kw):
    ax.plot(x, y, MARK[q], color=COLOR[q], ms=kw.pop("ms", SIZE[q]), mec="white", mew=0.7,
            zorder=kw.pop("zorder", 4), ls="none", **kw)


def precision_handles(quants=QUANTS):
    return [Line2D([], [], marker=MARK[q], color=COLOR[q], ls="none", ms=SIZE[q], mec="white",
                   mew=0.6, label=BITS[q]) for q in quants]


def dot_rows(ax, table, labels, xlabel, offsets=(0.2, 0.0, -0.2)):
    """One row per entry, one mark per precision, joined by a hairline."""
    for y, row in zip(range(len(table) - 1, -1, -1), table.itertuples(index=False)):
        vals = [getattr(row, q) for q in QUANTS]
        for q, x, off in zip(QUANTS, vals, offsets):
            ax.plot([0, x], [y + off] * 2, color=COLOR[q], lw=1.1, alpha=0.35, zorder=2,
                    solid_capstyle="butt")
            point(ax, x, y + off, q, clip_on=False)
    ax.set_yticks(range(len(table) - 1, -1, -1), labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color="#9A9A9A", lw=0.6)
    ax.grid(axis="x")
    ax.set_xlim(left=0)
    ax.set_ylim(-0.55, len(table) - 0.45)
    ax.set_xlabel(xlabel)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def load_success():
    raw = json.loads((ROOT / "results" / "all_runs_master.json").read_text(encoding="utf-8"))
    runs = pd.DataFrame([{**{k: e[k] for k in ["model", "size", "domain", "quant"]},
                          "success": e["metrics"]["success_rate"] * 100} for e in raw])
    runs["quant"] = runs["quant"].replace({"f16": "bf16", "q4_k_ms": "q4_k_m"})
    return runs.groupby(["model", "size", "domain", "quant"]).success.mean().unstack()


def fig_rq1():
    success = load_success()
    flips = json.loads((STATS / "precision_equivalence.json").read_text())["flips"]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT, 2.15), width_ratios=[1.15, 1, 0.95])
    by_model = success.groupby(level=[0, 1]).mean().loc[list(MODELS)]
    dot_rows(axes[0], by_model, MODELS.values(), "Mean success rate (%)")
    by_domain = success.groupby(level=2).mean().loc[list(DOMAINS)]
    dot_rows(axes[1], by_domain, DOMAINS.values(), "Mean success rate (%)", (0.17, 0, -0.17))
    axes[0].set_title("(a) By model")
    axes[1].set_title("(b) By domain")
    ax = axes[2]
    bars = [("16-bit repeated", flips["replicate_16bit"], "bf16"),
            ("8-bit", flips["q8_0"], "q8_0"), ("4-bit", flips["q4_k_m"], "q4_k_m")]
    for y, (_, f, q) in zip((2, 1, 0), bars):
        v = f["solved_regress_pct"]
        ax.barh(y, v, height=0.5, color=COLOR[q])
        ax.text(v + 0.5, y, f"{v:.1f}%", va="center", fontsize=8.3)
    ax.set_yticks((2, 1, 0), [b[0] for b in bars])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 25)
    ax.set_ylim(-0.55, 2.55)
    ax.grid(axis="x")
    ax.set_xlabel("Tasks solved at 16-bit that fail (%)")
    ax.set_title("(c) Solved tasks that fail")
    fig.legend(handles=precision_handles(), ncol=3, loc="lower center",
               bbox_to_anchor=(0.36, 0.97), frameon=False, handletextpad=0.2, columnspacing=1.6)
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_rq1")


def fig_rq2():
    share = pd.read_csv(STATS / "failure_outcomes.csv", index_col=0).T
    share.index = [i.capitalize() for i in share.index]
    share = share.rename(index={"Timeout": "Request timeout", "Other system error": "Other system error"})
    mal = json.loads((STATS / "failure_analysis.json").read_text())["malformed_pct"]
    mal = pd.DataFrame({"Successful": mal["success"], "Unsuccessful": mal["failure"]}).T
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 3.05), height_ratios=[6, 2.3])
    dot_rows(axes[0], share[QUANTS], share.index, "Share of unsuccessful task executions (%)")
    axes[0].set_title("(a) Failure types")
    dot_rows(axes[1], mal[QUANTS], mal.index, "Task executions with a malformed tool call (%)")
    axes[1].set_title("(b) Malformed tool calls by outcome")
    for ax in axes:
        ax.set_xlim(0, 60)
    axes[0].legend(handles=precision_handles(), loc="lower right", frameon=False,
                   handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(h_pad=0.9)
    save(fig, "fig_rq2")


def draw_pareto(ax):
    e = json.loads((STATS / "energy_tradeoffs.json").read_text())
    pts, best = e["config_means"], e["pareto_optimal"]
    front = sorted((pts[k]["energy"], pts[k]["success"]) for k in best)
    ax.plot(*zip(*front), color=INK, lw=1.0, ls=(0, (4, 2.5)), zorder=2)
    label_at = {("qwen3", "4B"): (24, 40.2, "center"), ("qwen3", "8B"): (4.75, 21.9, "left"),
                ("ministral3", "8B"): (5.5, 28.0, "left"), ("ministral3", "3B"): (4.85, 15.7, "left"),
                ("deepseek-r1-qwen", "7B"): (11.5, 3.6, "left"),
                ("deepseek-r1-qwen", "1.5B"): (9.9, 0.1, "left")}
    for (model, size), name in MODELS.items():
        xy = [pts[f"{model} {size} {q}"] for q in QUANTS]
        ax.plot([p["energy"] for p in xy], [p["success"] for p in xy], color="#B5B5B5", lw=0.9, zorder=1)
        for q, p in zip(QUANTS, xy):
            if f"{model} {size} {q}" in best:
                ax.plot(p["energy"], p["success"], "o", ms=9.5, mfc="none", mec=INK, mew=0.8, zorder=3)
            point(ax, p["energy"], p["success"], q, ms=SIZE[q] * 0.82,
                  zorder=6 if q == "q4_k_m" else 5, clip_on=False)
        x, y, ha = label_at[(model, size)]
        ax.text(x, y, name, ha=ha, va="center", fontsize=7.8,
                bbox={"fc": "white", "ec": "none", "pad": 0.6}, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 5, 10, 20, 40], ["2", "3", "5", "10", "20", "40"])
    ax.minorticks_off()
    ax.set_xlim(2.1, 40)
    ax.set_ylim(-1.5, 52)
    ax.grid(True)
    ax.set_xlabel("Energy per task (kJ, log scale)")
    ax.set_ylabel("Mean success rate (%)")


def draw_tradeoff(ax, labels):
    pairs = pd.read_csv(STATS / "energy_by_pair.csv")
    pairs = pairs[pairs["class"] != "floor"]
    ax.axhspan(-5, 5, color="#E8F5E9", zorder=0, lw=0)
    ax.axhline(0, color="#9A9A9A", lw=0.7, zorder=1)
    for q in ("q8_0", "q4_k_m"):
        for p in pairs[pairs.comparison == q].itertuples():
            ax.plot([p.energy_change_pct] * 2, [p.ci90_lo, p.ci90_hi], color=COLOR[q], lw=0.8,
                    alpha=0.45, zorder=2)
            point(ax, p.energy_change_pct, p.diff_pp, q)
    for (model, size, domain, q), (dx, dy, ha) in labels.items():
        p = pairs[(pairs.model == model) & (pairs["size"] == size) & (pairs.domain == domain)
                  & (pairs.comparison == q)].iloc[0]
        ax.annotate(f"{MODELS[(model, size)]}, {DOMAINS[domain]}", (p.energy_change_pct, p.diff_pp),
                    xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=7.6)
    ax.text(-71, 5.2, "±5 pp margin", ha="left", va="top", fontsize=7.3, color=MUTED)
    ax.set_xlim(-72, 0)
    ax.set_ylim(-17, 38)
    ax.set_yticks([-10, -5, 0, 5, 10, 20, 30], ["−10", "−5", "0", "+5", "+10", "+20", "+30"])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}".replace("-", "−"))
    ax.grid(axis="x")
    ax.set_xlabel("Energy per task relative to 16-bit (%)")
    ax.set_ylabel("Success-rate difference (pp)")


def fig_rq3():
    fig, axes = plt.subplots(1, 2, figsize=(TEXT, 3.05))
    draw_pareto(axes[0])
    axes[0].set_title("(a) Energy and success per configuration")
    axes[0].legend(handles=precision_handles() + [
        Line2D([], [], marker="o", color=INK, mfc="none", ms=8, mew=0.8, lw=1.0,
               ls=(0, (4, 2.5)), label="Pareto-optimal")],
        loc="upper left", frameon=False, handletextpad=0.4, borderaxespad=0.1)
    draw_tradeoff(axes[1], LABELS)
    axes[1].set_title("(b) Change against 16-bit per model-domain pair")
    axes[1].legend(handles=precision_handles(QUANTS[1:]), loc="upper right", frameon=False,
                   handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(w_pad=2)
    save(fig, "fig_rq3")


LABELS = {("ministral3", "3B", "webshop", "q4_k_m"): (6, 0, "left"),
          ("ministral3", "3B", "webshop", "q8_0"): (6, 4, "left"),
          ("qwen3", "8B", "webshop", "q4_k_m"): (-6, -5, "right"),
          ("ministral3", "3B", "dbbench", "q4_k_m"): (4, -14, "center")}


def fig_tradeoff():
    fig, ax = plt.subplots(figsize=(COLUMN, 2.35))
    draw_tradeoff(ax, LABELS)
    ax.legend(handles=precision_handles(QUANTS[1:]), loc="upper right", frameon=False,
              handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout()
    save(fig, "fig_tradeoff")


def run_paper_figures():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_rq1()
    fig_rq2()
    fig_rq3()
    fig_tradeoff()
    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    run_paper_figures()
