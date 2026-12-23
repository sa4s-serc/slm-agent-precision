"""
energy_tradeoffs.py
===================
RQ3 as reported in the paper: paired energy, latency and memory comparisons
over the 24 model-domain pairs, the per-pair success-energy classification,
and sensitivity of the energy savings to timeouts and to replicate 1 (the
Ministral3 OS replicates differ by up to 4.4x in energy).

Requires output/precision_equivalence.csv (run precision_equivalence.py first).
Outputs: output/energy_tradeoffs.json, output/energy_by_pair.csv
"""

import json
from pathlib import Path

import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
PAIR = ["model", "size", "domain"]
CONTRASTS = [("q8_0", "bf16"), ("q4_k_m", "bf16"), ("q4_k_m", "q8_0")]


def load_runs():
    raw = json.loads((ROOT / "results" / "all_runs_master.json").read_text(encoding="utf-8"))
    runs = pd.DataFrame([{**{k: e[k] for k in PAIR + ["quant", "run"]}, **e["metrics"]}
                         for e in raw])
    runs["quant"] = runs["quant"].replace({"f16": "bf16", "q4_k_ms": "q4_k_m"})
    return runs


def compare(wide):
    p = multipletests([stats.wilcoxon(wide[a], wide[b]).pvalue for a, b in CONTRASTS],
                      method="holm")[1]
    return {f"{a} vs {b}": {
        "median_change_pct": ((wide[a] / wide[b] - 1) * 100).median(),
        "mean_change_pct": (wide[a].mean() / wide[b].mean() - 1) * 100,
        "n_lower": int((wide[a] < wide[b]).sum()), "p_holm": q}
        for (a, b), q in zip(CONTRASTS, p)}


def medians(wide):
    return {q: ((wide[q] / wide["bf16"] - 1) * 100).median() for q in ("q8_0", "q4_k_m")}


def classify(row):
    if row.decision == "floor":
        return "floor"
    if row.measurable_loss:
        return "measurable loss"
    return "no measurable loss" if row.non_inferior else "inconclusive"


def pareto(points):
    """Labels not dominated on (lower energy, higher success)."""
    return [i for i, a in points.iterrows()
            if not any((b.energy <= a.energy and b.success >= a.success
                        and (b.energy < a.energy or b.success > a.success))
                       for _, b in points.iterrows())]


def run_energy_tradeoffs():
    runs = load_runs()
    energy = runs.groupby(PAIR + ["quant"]).energy_per_task.mean().unstack() / 1000
    dep = pd.read_csv(ROOT / "results" / "deployment_metrics_agg.csv")
    dep = dep.set_index(PAIR + ["quant"])
    out = {"energy_per_task": compare(energy)}
    for col in ("mean_task_s", "throughput_tpm", "gpu_mem_peak_mib"):
        out[col] = compare(dep[col].unstack())

    counts = runs.groupby(PAIR + ["quant"])[["agent_failed", "total_tasks"]].sum()
    rate = (counts.agent_failed / counts.total_tasks).unstack().max(axis=1)
    late = runs[runs.run != "run1"].groupby(PAIR + ["quant"]).energy_per_task.mean().unstack()
    spread = runs.groupby(PAIR + ["quant"]).energy_per_task.agg(lambda x: x.max() / x.min())
    out["sensitivity"] = {
        "pairs_without_timeouts": {"n": int((rate == 0).sum()), **medians(energy[rate == 0])},
        "without_replicate_1": medians(late),
        "largest_replicate_spread": {" ".join(k): v for k, v in spread.nlargest(6).items()},
        "median_replicate_spread": spread.median()}

    eq = pd.read_csv(OUTPUT_DIR / "precision_equivalence.csv")
    change = pd.concat({q: (energy[q] / energy["bf16"] - 1) * 100 for q in ("q4_k_m", "q8_0")},
                       names=["comparison"]).rename("energy_change_pct").reset_index()
    pairs = eq.merge(change, on=PAIR + ["comparison"])
    pairs["class"] = pairs.apply(classify, axis=1)
    pairs.to_csv(OUTPUT_DIR / "energy_by_pair.csv", index=False)
    out["classes"] = {q: g["class"].value_counts().to_dict() for q, g in pairs.groupby("comparison")}
    out["losses"] = pairs[pairs["class"] == "measurable loss"][
        PAIR + ["comparison", "diff_pp", "ci90_lo", "ci90_hi", "energy_change_pct"]
    ].round(1).to_dict("records")
    out["more_energy"] = pairs[pairs.energy_change_pct > 0][
        PAIR + ["comparison", "class", "energy_change_pct"]].round(1).to_dict("records")

    config = runs.groupby(["model", "size", "domain", "quant"])[["energy_per_task", "success_rate"]].mean()
    config = config.groupby(["model", "size", "quant"]).mean()
    points = pd.DataFrame({"energy": config.energy_per_task / 1000, "success": config.success_rate * 100})
    points.index = [" ".join(i) for i in points.index]
    out["config_means"] = points.round(2).to_dict("index")
    out["pareto_optimal"] = pareto(points)

    (OUTPUT_DIR / "energy_tradeoffs.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=lambda v: round(float(v), 4)))
    return out


if __name__ == "__main__":
    run_energy_tradeoffs()
