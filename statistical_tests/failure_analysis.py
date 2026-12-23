"""
failure_analysis.py
===================
RQ2 as reported in the paper: how attempts end (recorded finish status), and
how often tool calls are malformed, counted on successful and unsuccessful
attempts separately so that formatting is not confused with the cause of
failure. Supersedes the taxonomy in rq2_tests.py, which labelled every failed
attempt containing one malformed call "invalid format" regardless of how the
episode ended.

Output: output/failure_analysis.json, output/failure_outcomes.csv
"""

import json
import sys
from pathlib import Path

import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task_records import OUTCOMES, QUANTS, load_task_records  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
PAIR = ["model", "size", "domain"]
CONTRASTS = [("q8_0", "bf16"), ("q4_k_m", "bf16"), ("q4_k_m", "q8_0")]


def compare(rate):
    """Friedman over the 24 pairs, then Holm-corrected Wilcoxon contrasts."""
    rate = rate[QUANTS].round(10)  # float noise must not break ties
    fr = stats.friedmanchisquare(*(rate[q] for q in QUANTS))
    p = [stats.wilcoxon(rate[a], rate[b]).pvalue if (rate[a] != rate[b]).any() else 1.0
         for a, b in CONTRASTS]
    return {"mean": rate.mean().to_dict(), "friedman_p": fr.pvalue,
            "kendall_w": fr.statistic / (2 * len(rate)),
            "holm_p": dict(zip(["8v16", "4v16", "4v8"], multipletests(p, method="holm")[1]))}


def run_failure_analysis():
    df = load_task_records()
    df["system_error"] = df.outcome.isin(["timeout", "other system error"])
    out = {"tests": {}}
    dummies = pd.get_dummies(df.outcome).astype(float).assign(
        **{"any system error": df.system_error, "malformed": df.malformed})
    for col in OUTCOMES + ["any system error", "malformed"]:
        rate = dummies[col].groupby([df[c] for c in PAIR + ["quant"]]).mean().unstack() * 100
        out["tests"][col] = compare(rate)
    failed = df[df.success == 0]
    share = (failed.groupby("quant").outcome.value_counts(normalize=True).unstack()
             .reindex(index=QUANTS, columns=OUTCOMES) * 100)
    share.to_csv(OUTPUT_DIR / "failure_outcomes.csv")
    out["share_of_failures_pct"] = share.T.to_dict()
    out["count_by_outcome"] = df.outcome.value_counts().to_dict()
    ran = df[~df.system_error]
    out["malformed_pct"] = {
        name: (g.groupby("quant").malformed.mean() * 100).to_dict()
        for name, g in (("all", ran), ("success", ran[ran.success == 1]),
                        ("failure", ran[ran.success == 0]))}
    out["wrong_results_with_empty_answer"] = (
        df[df.outcome == "wrong result"].groupby("quant").empty_answer.agg(["sum", "mean"]).T.to_dict())
    lim = df[df.outcome == "turn limit"]
    out["turn_limit"] = {
        "n": len(lim), "looped_pct": lim.looped.mean() * 100,
        "looped_pct_by_quant": (lim.groupby("quant").looped.mean() * 100).to_dict(),
        "looped_or_malformed_pct": (lim.looped | lim.malformed).mean() * 100}
    err = df.sort_values(["folder", "timestamp_ms"])
    err["gap_s"] = err.groupby("folder").timestamp_ms.diff() / 1000
    gap = err[err.outcome == "timeout"].gap_s
    out["timeouts"] = {"n": int((df.outcome == "timeout").sum()),
                       "min_gap_s": gap.min(), "median_gap_s": gap.median(),
                       "time_share_pct": (err[err.outcome == "timeout"].groupby("quant").gap_s.sum()
                                          / err.groupby("quant").gap_s.sum() * 100).to_dict()}
    cases = {}
    for m, s, d in [("ministral3", "3B", "webshop"), ("ministral3", "3B", "dbbench"),
                    ("qwen3", "8B", "webshop"), ("qwen3", "4B", "webshop")]:
        g = df[(df.model == m) & (df["size"] == s) & (df.domain == d)]
        r = g[~g.system_error]
        cases[f"{m} {s} {d}"] = {
            "outcomes": g.groupby("quant").outcome.value_counts().unstack(fill_value=0).T.to_dict(),
            "malformed_pct": (r.groupby("quant").malformed.mean() * 100).to_dict()}
    out["cases"] = cases
    by_model = df.groupby(["model", "size"])
    out["by_model"] = {" ".join(k): {**(g.outcome.value_counts(normalize=True) * 100).to_dict(),
                                      "malformed_pct": g[~g.system_error].malformed.mean() * 100}
                       for k, g in by_model}
    (OUTPUT_DIR / "failure_analysis.json").write_text(
        json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=lambda v: round(float(v), 4)))
    return out


if __name__ == "__main__":
    run_failure_analysis()
