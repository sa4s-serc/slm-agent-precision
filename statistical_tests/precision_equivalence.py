"""
precision_equivalence.py
========================
Task-clustered equivalence and outcome-flip analyses used in the paper
(supersedes the Wilcoxon-based TOST in tost_equivalence.py, which tests the
median of differences in {-1, 0, +1} rather than the success-rate difference).

* Attempts ending in a system error count as unsuccessful, matching the
  success rates in Table I. `--exclude-errors` drops them (sensitivity check).
* Per model-domain pair, each task's outcome is averaged over the three
  replicates; TOST uses paired t-tests on task-level differences (margin
  +-5 pp, alpha 0.05), i.e. the 90% CI must lie inside (-5, +5). Non-inferior:
  lower bound > -5. A bootstrap over tasks is a sensitivity check.
* Floor pairs: success below 1.25% at both precisions.
* Pooled: mean difference with all observations of the same benchmark task
  (domain + task id, shared by six models) in one cluster, and a logistic GEE
  with the same clusters.
* Outcome flips between run-matched tasks against the flip rate between
  replicates at 16-bit; exact McNemar test.

Outputs: output/precision_equivalence.csv, output/precision_equivalence.json
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task_records import load_task_records  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
MARGIN, FLOOR = 5.0, 1.25  # pp
REF, TESTS = "bf16", ["q4_k_m", "q8_0"]
PAIR = ["model", "size", "domain"]
ERRORS = ["timeout", "other system error"]


def decide(lo, hi, ref, test):
    if ref < FLOOR and test < FLOOR:
        return "floor"
    if lo > -MARGIN and hi < MARGIN:
        return "equivalent"
    if lo > MARGIN:
        return "superior"
    if lo > -MARGIN:
        return "non-inferior"
    return "regression" if hi < 0 else "inconclusive"


def per_pair(df, value="success"):
    rng = np.random.default_rng(1)
    means = df.groupby(PAIR + ["quant", "task_index"])[value].mean().unstack("quant") * 100
    rows = []
    for (model, size, domain), cell in means.groupby(level=[0, 1, 2]):
        for test in TESTS:
            x = cell[[test, REF]].dropna()
            d = (x[test] - x[REF]).to_numpy()
            mean, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            half = stats.t.ppf(0.95, len(d) - 1) * se
            boot = rng.choice(d, (4000, len(d))).mean(axis=1)
            lo, hi = mean - half, mean + half
            b_lo, b_hi = np.percentile(boot, [5, 95])
            ref, tst = x[REF].mean(), x[test].mean()
            rows.append({
                "model": model, "size": size, "domain": domain, "comparison": test,
                "n_tasks": len(d), "sr_ref": ref, "sr_test": tst, "diff_pp": mean,
                "ci90_lo": lo, "ci90_hi": hi, "boot90_lo": b_lo, "boot90_hi": b_hi,
                "equivalent": lo > -MARGIN and hi < MARGIN,
                "non_inferior": lo > -MARGIN, "measurable_loss": hi < 0,
                "decision": decide(lo, hi, ref, tst),
                "boot_decision": decide(b_lo, b_hi, ref, tst),
            })
    return pd.DataFrame(rows)


def pooled(df):
    out = {}
    df = df.assign(task=df.domain + df.task_index.astype(str),
                   pair=df.model + df["size"] + df.domain)
    means = df.groupby(["pair", "task", "quant"]).success.mean().unstack() * 100
    for test in TESTS:
        d = (means[test] - means[REF]).dropna()
        fit = sm.OLS(d.to_numpy(), np.ones(len(d))).fit(
            cov_type="cluster",
            cov_kwds={"groups": d.index.get_level_values("task").astype("category").codes})
        lo, hi = fit.conf_int(alpha=0.10)[0]
        out[test] = {"diff_pp": d.mean(), "ci90": [lo, hi]}
    # pairs without a single success carry no information in a logistic model
    sub = df[df.groupby("pair").success.transform("sum") > 0].sort_values("task")
    gee = smf.gee(f"success ~ C(quant, Treatment('{REF}')) + C(pair)", "task", sub,
                  family=sm.families.Binomial(),
                  cov_struct=sm.cov_struct.Independence()).fit()
    for test in TESTS:
        key = next(k for k in gee.params.index if test in k)
        out[test]["gee_or"] = np.exp(gee.params[key])
        out[test]["gee_ci95"] = np.exp(gee.conf_int().loc[key]).tolist()
    return out


def flips(df):
    out = {}
    wide = df.pivot_table(index=PAIR + ["run", "task_index"], columns="quant", values="success")
    for test in TESTS:
        w = wide[[REF, test]].dropna()
        reg = int(((w[REF] == 1) & (w[test] == 0)).sum())
        imp = int(((w[REF] == 0) & (w[test] == 1)).sum())
        out[test] = {"regressions": reg, "improvements": imp,
                     "flip_pct": (reg + imp) / len(w) * 100,
                     "solved_regress_pct": reg / (w[REF] == 1).sum() * 100,
                     "mcnemar_p": stats.binomtest(reg, reg + imp).pvalue,
                     "max_pair_flip_pct": (w[REF] != w[test]).groupby(level=[0, 1, 2]).mean().max() * 100}
    r = df[df.quant == REF].pivot_table(index=PAIR + ["task_index"], columns="run", values="success")
    reg = solved = disc = n = 0
    for a, b in itertools.permutations(r.columns, 2):
        x = r[[a, b]].dropna()
        reg += ((x[a] == 1) & (x[b] == 0)).sum()
        solved += (x[a] == 1).sum()
        disc += (x[a] != x[b]).sum()
        n += len(x)
    out["replicate_16bit"] = {"flip_pct": disc / n * 100, "solved_regress_pct": reg / solved * 100}
    return out


def summarise(pairs):
    out = {}
    for test, g in pairs.groupby("comparison"):
        strong = g[g.sr_ref >= 10]
        out[test] = {
            "decisions": g.decision.value_counts().to_dict(),
            "equivalent": int(g.equivalent.sum()), "non_inferior": int(g.non_inferior.sum()),
            "bootstrap_disagreements": [
                " ".join(r) for r in g.loc[g.decision != g.boot_decision, PAIR].itertuples(index=False)],
            "ref_at_least_10pct": {"n": len(strong), "equivalent": int(strong.equivalent.sum()),
                                   "non_inferior": int(strong.non_inferior.sum())}}
    return out


def run_precision_equivalence(exclude_errors=False):
    df = load_task_records()
    if exclude_errors:
        df = df[~df.outcome.isin(ERRORS)]
    pairs = per_pair(df)
    web = df[df.domain == "webshop"]
    strict = per_pair(web.assign(full=(web.score >= 1).astype(int)), "full")
    cols = PAIR + ["comparison", "sr_ref", "sr_test", "diff_pp", "ci90_lo", "ci90_hi", "decision"]
    result = {"system_errors": "excluded" if exclude_errors else "count as failures",
              "summary": summarise(pairs), "pooled": pooled(df), "flips": flips(df),
              "webshop_graded": per_pair(web, "score")[cols].round(2).to_dict("records"),
              "webshop_full_reward": strict[cols].round(2).to_dict("records")}
    if not exclude_errors:
        pairs.to_csv(OUTPUT_DIR / "precision_equivalence.csv", index=False)
        (OUTPUT_DIR / "precision_equivalence.json").write_text(
            json.dumps(result, indent=2, default=float), encoding="utf-8")
    show = {k: v for k, v in result.items() if not k.startswith("webshop")}
    print(json.dumps(show, indent=1, default=lambda v: round(float(v), 3)))
    return result


if __name__ == "__main__":
    run_precision_equivalence("--exclude-errors" in sys.argv)
