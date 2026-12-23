"""
paper_tables.py
===============
LaTeX bodies of the paper's tables, from the analysis outputs.

Outputs (docs/paper_tables/):
  configurations_left.tex, configurations_right.tex  Table I (two halves)
  equivalence.tex          Table II, all 24 model-domain pairs
  equivalence_short.tex    the 17-18 pairs above the floor (short paper)
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STATS = Path(__file__).resolve().parent / "output"
OUT = ROOT / "docs" / "paper_tables"
MODELS = [("deepseek-r1-qwen", "1.5B", "DeepSeek-R1"), ("deepseek-r1-qwen", "7B", "DeepSeek-R1"),
          ("ministral3", "3B", "Ministral3"), ("ministral3", "8B", "Ministral3"),
          ("qwen3", "4B", "Qwen3"), ("qwen3", "8B", "Qwen3")]
DOMAINS = [("alfworld", "ALFWorld", "ALF"), ("dbbench", "DB", "DB"), ("os", "OS", "OS"),
           ("webshop", "WebShop", "WS")]
SYMBOL = {"floor": r"$\circ$", "equivalent": r"$\equiv$", "superior": r"$\uparrow$",
          "non-inferior": r"$\succeq$", "regression": r"$\downarrow$", "inconclusive": "?"}


def configurations():
    raw = json.loads((ROOT / "results" / "all_runs_master.json").read_text(encoding="utf-8"))
    runs = pd.DataFrame([{**{k: e[k] for k in ("model", "size", "domain", "quant")},
                          "success": e["metrics"]["success_rate"] * 100,
                          "energy": e["metrics"]["energy_per_task"] / 1000} for e in raw])
    runs["quant"] = runs["quant"].replace({"f16": "bf16", "q4_k_ms": "q4_k_m"})
    keys = ["model", "size", "domain", "quant"]
    dep = pd.read_csv(ROOT / "results" / "deployment_metrics_agg.csv").set_index(keys)
    t = runs.groupby(keys).mean().join(dep[["mean_task_s", "throughput_tpm", "gpu_mem_peak_mib"]])
    cols = [("success", ".1f", max), ("energy", ".2f", min), ("mean_task_s", ".1f", min),
            ("throughput_tpm", ".2f", max), ("gpu_mem_peak_mib", ".0f", min)]
    blocks = []
    for d, name, _ in DOMAINS:
        best = {c: f(t.xs(d, level="domain")[c]) for c, _, f in cols}
        lines = []
        for i, (m, s, fam) in enumerate(MODELS):
            for j, (q, bits) in enumerate((("q4_k_m", 4), ("q8_0", 8), ("bf16", 16))):
                row = t.loc[(m, s, d, q)]
                cells = [r"\textbf{%s}" % format(row[c], f) if row[c] == best[c] else format(row[c], f)
                         for c, f, _ in cols]
                lead = [r"\multirow{18}{*}{%s}" % name if i == j == 0 else "",
                        r"\multirow{6}{*}{%s}" % fam if i % 2 == 0 and j == 0 else "",
                        r"\multirow{3}{*}{%s}" % s if j == 0 else "", str(bits)]
                lines.append(" & ".join(lead + cells) + r" \\")
            if i < 5:
                lines.append(r"\cmidrule(l){%d-9}" % (2 if i % 2 else 3))
        blocks.append("\n".join(lines))
    (OUT / "configurations_left.tex").write_text("\n\\midrule\n".join(blocks[:2]) + "\n")
    (OUT / "configurations_right.tex").write_text("\n\\midrule\n".join(blocks[2:]) + "\n")


def number(v, sign=True):
    text = f"{abs(v):.1f}"
    if text == "0.0":
        return text
    return ("$-$" if v < 0 else "+" if sign else "") + text


def cell(r):
    if r.decision == "floor":
        return f"{number(r.diff_pp)} {SYMBOL['floor']}"
    # a bound that rounds to zero keeps two decimals, so that its sign stays visible
    hi = number(r.ci90_hi) if abs(r.ci90_hi) >= 0.05 else f"$-$0.0{abs(r.ci90_hi) * 100:.0f}"
    return f"{number(r.diff_pp)} [{number(r.ci90_lo)}, {hi}] {SYMBOL[r.decision]}"


def equivalence(name, drop_floor=False):
    eq = pd.read_csv(STATS / "precision_equivalence.csv").set_index(
        ["model", "size", "domain", "comparison"])
    groups = []
    for m, s, fam in MODELS:
        rows = []
        for d, _, short in DOMAINS:
            a, b = eq.loc[(m, s, d, "q4_k_m")], eq.loc[(m, s, d, "q8_0")]
            if drop_floor and a.decision == b.decision == "floor":
                continue
            rows.append(f"& {short} & {a.sr_ref:.1f} & {cell(a)} & {cell(b)} \\\\")
        if rows:
            rows[0] = r"\multirow{%d}{*}{%s-%s} " % (len(rows), fam, s) + rows[0]
            groups.append("\n".join(rows))
    (OUT / name).write_text("\n\\midrule\n".join(groups) + "\n")


def run_paper_tables():
    OUT.mkdir(parents=True, exist_ok=True)
    configurations()
    equivalence("equivalence.tex")
    equivalence("equivalence_short.tex", drop_floor=True)
    print(f"Tables written to {OUT}")


if __name__ == "__main__":
    run_paper_tables()
