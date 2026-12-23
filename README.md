<div align="center">

# Do We Really Need Full Precision? Evaluating Energy-Performance Trade-offs in SLM-based Agentic Systems

**Replication Package**

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25556804-1682D4.svg?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.25556804)
[![Venue](https://img.shields.io/badge/CAIN%20'27-Short%20Paper-6f42c1.svg)](https://conf.researchr.org/home/cain-2027)
[![License](https://img.shields.io/badge/License-Apache%202.0-brightgreen.svg)](LICENSE)
[![Benchmark](https://img.shields.io/badge/Benchmark-AgentBench-orange.svg)](https://github.com/THUDM/AgentBench)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)

**Gautham Binu · Arihant Tripathy · Sona F. Shukoor · Arathy S · Alvin Dominic Lopez · Aneetta Sara Shany · Dimple A. Shahjahan · Karthik Vaidhyanathan**

TKM College of Engineering, Kerala, India · Software Engineering Research Center, IIIT Hyderabad, India

</div>

---

This repository is the replication package for the paper *Do We Really Need Full Precision? Evaluating Energy-Performance Trade-offs in SLM-based Agentic Systems*, accepted as a short paper at CAIN 2027. It contains the experiment code, the raw logs and energy measurements of all 216 runs, and the analysis scripts that produce the tables and figures of the paper. The numbers reported in the paper can be reproduced from the logs without running any model.

## Abstract

Engineering teams run agents built on small language models (SLMs) on local hardware, where the numerical precision of the model is a key configuration decision. Lower precision promises reduced energy use, but its effect on success in multi-turn tasks has rarely been measured together with the energy it saves. We conduct a controlled experiment with six SLMs, three precisions (**16-, 8-, and 4-bit**), and four task domains of the **AgentBench** benchmark, repeated three times (216 runs, 40,662 task executions). For each of the 24 model-domain pairs, we test the equivalence of success rates within ±5 percentage points and compare energy. For the models, quantization stack, hardware, and tasks studied, 8-bit achieved most of the energy savings with limited risk to task success. 4-bit saved the most energy but should be tested on the target tasks before adoption.

## Key Results

All values compare a lower precision with 16-bit over the 24 model-domain pairs. Energy is CPU (RAPL) + GPU (NVML).

| | 8-bit | 4-bit |
|---|---:|---:|
| Median change in energy per task | −27.4% | −37.9% |
| Pairs with equivalent success (±5 pp) | 20 of 24 | 15 of 24 |
| Of these, pairs that solve almost no tasks at either precision | 7 | 6 |
| Tasks solved at 16-bit that fail | 13.5% | 20.8% |

For comparison, 9.2% of the tasks solved at 16-bit fail when 16-bit is simply repeated.

<p align="center">
  <img src="docs/paper_figures/fig_rq3.png" width="85%" alt="Energy and success per configuration, and change against 16-bit per model-domain pair">
</p>

## Quick Navigation

| What you want | Where to go |
|---|---|
| Raw experiment logs | [`new_outputs/`](new_outputs/) |
| Processed results & figures | [`results/`](results/) |
| Statistical test scripts | [`statistical_tests/`](statistical_tests/) |
| Evaluation pipeline | [`evaluation/`](evaluation/) |
| Reproduce all analyses | [Reproduce Results](#reproduce-results) |
| Reproduce from scratch | [Re-run Experiments](#re-run-experiments) |

---

## Repository Structure

```
.
├── new_outputs/               # Raw experiment logs (216 runs)
│   └── TIMESTAMP_model-run/   # One folder per run
│       ├── config.yaml            # Exact agent/task configuration used
│       ├── resource_metrics.json  # GPU/CPU energy & memory telemetry
│       └── agent/domain-std/
│           ├── runs.jsonl         # Per-task outcomes + timestamps
│           └── error.jsonl        # System-level errors
│
├── results/                   # Processed datasets and figures
│   ├── all_runs_master.json       # Run-level metrics (primary input to stats)
│   ├── master_results.csv         # Same, CSV format
│   ├── deployment_metrics.csv     # Per-run latency/memory metrics (new)
│   ├── deployment_metrics_agg.csv # Aggregated deployment metrics
│   ├── deployment_table.csv       # Publication-ready deployment table
│   ├── fig_deployment_metrics.pdf # Deployment metrics figure (new)
│   ├── runs/                      # Per-run JSON files by model/size/quant/domain
│   ├── aggregated/                # Comparison tables by dimension
│   ├── rq_plots/                  # RQ figures and summary tables
│   └── domain_plots/              # Per-domain breakdown figures
│
├── statistical_tests/         # All statistical analyses
│   ├── data_loader.py             # Shared data loading utilities
│   ├── rq1_tests.py               # RQ1: scale & quantization on success
│   ├── rq2_tests.py               # RQ2: failure composition
│   ├── rq3_tests.py               # RQ3: effectiveness-efficiency trade-off
│   ├── task_records.py            # All 40,662 attempts, system errors included
│   ├── precision_equivalence.py   # Task-clustered equivalence and outcome flips (paper)
│   ├── failure_analysis.py        # How attempts end, malformed tool calls (paper)
│   ├── energy_tradeoffs.py        # Energy savings and success-energy classes (paper)
│   ├── paper_figures.py           # Figures of the paper
│   ├── paper_tables.py            # LaTeX tables of the paper
│   ├── tost_equivalence.py        # Earlier Wilcoxon-based TOST (superseded)
│   ├── deployment_metrics.py      # Operational deployment metrics
│   ├── run_all_tests.py           # Master runner for all analyses
│   ├── results_glossary.md        # Guide to interpreting all result keys
│   └── output/                    # Statistical test outputs (JSON + figures)
│
├── evaluation/                # Metric computation and aggregation pipeline
│   ├── run_pipeline.py            # One-command pipeline runner
│   ├── compute_metric.py          # Parses raw logs → per-run metrics
│   ├── aggregate_result.py        # Aggregates runs → comparison tables
│   ├── rq_plots.py                # Generates RQ figures
│   └── domain_plots.py            # Generates per-domain figures
│
├── src/                       # AgentBench agent & task client code
├── configs/                   # Experiment configuration files
│   ├── eval_config.yaml           # Paths and settings for evaluation pipeline
│   ├── agents/                    # Agent (LLM) definitions
│   ├── tasks/                     # Task environment definitions
│   └── assignments/               # Per-run assignment configs (one per run)
├── data/                      # Task data for each AgentBench domain
├── trial_outputs/, trial_tests/  # Early trial runs, not used in the paper
├── extra/                     # Docker Compose and container entrypoints
└── requirements.txt           # Python dependencies
```

---

## Experimental Design

| Factor | Levels |
|---|---|
| **Model families** | Qwen3 · Ministral3 · DeepSeek-R1-Distill-Qwen |
| **Parameter scales** | 1.5 B · 3 B · 4 B · 7 B · 8 B |
| **Quantization levels** | BF16/F16 (baseline) · Q8_0 · Q4_K_M |
| **Domains** | OS Interaction · Database (DB) · WebShop · ALFWorld |
| **Replicates** | 3 independent runs per configuration |
| **Total runs** | 216 |
| **Task attempts** | 40,662 (753 tasks), of which 1,276 ended in a system error and count as unsuccessful |

All models were served locally via **Ollama** using **GGUF** weights on a single **NVIDIA RTX 4090** with no concurrent workloads.

---

## Reproduce Results

All analyses run entirely from the pre-collected logs in `new_outputs/` — no model re-execution required.

### Prerequisites

```bash
# Python 3.10+ recommended
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -r statistical_tests/requirements.txt
```

### Step 1 — Recompute metrics from raw logs

```bash
cd evaluation
python run_pipeline.py
```

This reads every `runs.jsonl` and `resource_metrics.json` in `new_outputs/`, recomputes all metrics, and writes:
- `results/all_runs_master.json` — primary dataset
- `results/runs/` — per-run JSON files
- `results/aggregated/` — dimension comparison tables
- `results/rq_plots/` — RQ figures
- `results/domain_plots/` — per-domain figures

> The pre-computed outputs already exist in `results/` and match the paper exactly.
> Re-running `run_pipeline.py` will overwrite them with identical values.

### Step 2 — Run statistical tests

```bash
cd statistical_tests

# Numbers and figures of the paper
python run_all_tests.py paper

# Every analysis, including the exploratory and superseded ones
python run_all_tests.py

# Or run individual analyses:
python run_all_tests.py rq1         # RQ1: scale & quantization on success
python run_all_tests.py rq2         # RQ2: failure composition
python run_all_tests.py rq3         # RQ3: effectiveness-efficiency trade-off
python run_all_tests.py tost        # Earlier Wilcoxon-based TOST (superseded)
python run_all_tests.py deployment  # Operational deployment metrics
```

Outputs go to `statistical_tests/output/` and `results/`.

### Step 3 — Check key outputs

| File | Contents |
|---|---|
| `results/all_runs_master.json` | Run-level metrics for all 216 runs |
| `statistical_tests/output/precision_equivalence.csv` | Per-pair success, difference, 90% CI and decision (paper Table II) |
| `statistical_tests/output/precision_equivalence.json` | Equivalence counts, pooled estimates, outcome flips, WebShop scoring checks |
| `statistical_tests/output/failure_analysis.json` | How attempts end, malformed tool calls, timeouts |
| `statistical_tests/output/energy_tradeoffs.json` | Energy, latency and memory changes, Pareto-optimal configurations, sensitivity |
| `docs/paper_figures/` | Figures of the paper. The study design figure can be edited in draw.io (`studydesign-v6.drawio`) |
| `docs/paper_tables/` | LaTeX tables of the paper |
| `statistical_tests/output/rq1_results.json` | Tests 1–5 (ANOVA, KW, LMM, Spearman, CMH) |
| `statistical_tests/output/rq2_results.json` | Tests 6–10 (Chi-square, MLR, Friedman, CoDA, Bootstrap) |
| `statistical_tests/output/rq3_results.json` | Tests 11–15 (Pareto, MANOVA, Spearman, Efficiency ratio, Δ) |
| `statistical_tests/output/tost_results.json` | Earlier Wilcoxon-based TOST (superseded) |
| `results/deployment_metrics_agg.csv` | Aggregated latency / throughput / memory |
| `results/deployment_table.csv` | Publication-ready deployment table |
| `results/fig_deployment_metrics.pdf` | Deployment metrics bar chart |

---

## Re-run Experiments

> **Warning:** Full re-execution requires an NVIDIA GPU with ≥24 GB VRAM, Docker, and Ollama installed. Total compute time was approximately **3 weeks** on an RTX 4090.

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Pull models via Ollama

```bash
# Example: pull Qwen3-4B at all three quantization levels
ollama pull hf.co/unsloth/Qwen3-4B-Thinking-2507-GGUF:Q4_K_M
ollama pull hf.co/unsloth/Qwen3-4B-Thinking-2507-GGUF:Q8_0
ollama pull hf.co/unsloth/Qwen3-4B-Thinking-2507-GGUF:F16

# configs/README.md lists the tag used for every configuration
```

### 3. Start task environments (Docker)

Run in a dedicated terminal and keep it running throughout the experiment:

```bash
# OS Interaction
docker compose -f extra/docker-compose.yml up redis controller os_interaction-std

# Database
docker compose -f extra/docker-compose.yml up redis controller dbbench-std

# ALFWorld
docker compose -f extra/docker-compose.yml up redis controller alfworld-std

# WebShop
docker compose -f extra/docker-compose.yml up redis controller webshop-std
```

### 4. Run an agent

```bash
# Edit configs/assignments/os_only.yaml to uncomment the desired model
python -m src.assigner --config configs/assignments/os_only.yaml
```

Output is written to `new_outputs/{TIMESTAMP}_{agent}-run{N}/`.

**Resource monitoring** must be started separately before each run:

```bash
python -m src.utils.monitor --output new_outputs/{TIMESTAMP}_{agent}-run{N}/resource_metrics.json
```

### 5. Configuration files

Each run in `new_outputs/` contains a `config.yaml` that records the exact agent and task configuration. Use these to reproduce any individual run precisely.

---

## Raw Log Format

### `runs.jsonl` — Per-task outcomes

Each line is a JSON object for one completed task:

```json
{
  "index":  42,
  "error":  null,
  "output": {
    "index":  42,
    "status": "completed",
    "result": {
      "reward":   1,
      "status":   "completed",
      "messages": [ ... ],
      "metrics":  { "score": 1 }
    }
  },
  "time": { "timestamp": 1773121938273, "str": "2026-03-10 11:22:18" }
}
```

| Field | Meaning |
|---|---|
| `index` | Integer task ID (0-based, fixed across all runs of the same domain) |
| `output.result.reward` | Task score from 0 to 1. A task counts as solved if the score is above 0. Only WebShop gives partial scores |
| `output.result.messages` | Transcript. The client logs each distinct message once and builds the next prompt from that log, so repeated messages appear only once and the number of messages is not the number of turns |
| `output.status` | Terminal status: `completed` · `task limit reached` · `task error` · `agent invalid action` |
| `time.timestamp` | Unix millisecond timestamp of task completion |

### `error.jsonl` — System-level errors

Attempts that ended without a result. Two thirds are `AGENT_FAILED`, raised after three consecutive 120 s request timeouts. The rest are failures while interacting with the environment. All of them count as unsuccessful attempts.

### `resource_metrics.json` — Hardware telemetry

```json
{
  "gpu_mem_peak":      8480.4,
  "gpu_power_avg":     250.4,
  "gpu_energy_joules": 2556350.98,
  "cpu_energy_joules": 423207.14,
  "total_energy_joules": 2979558.13
}
```

Sampled every 0.5 seconds using `pynvml` (GPU) and `pyRAPL` (CPU) during each run.

---

## What the Analyses Measure

The numbers in the paper come from `precision_equivalence.py`, `failure_analysis.py` and `energy_tradeoffs.py`. Attempts that end in a system error count as unsuccessful, and all tests treat the three replicates of a task as repeated measurements of the same task.

### RQ1 — Effect of precision on task success
Paired TOST on task-level differences (±5 pp margin) for each of the 24 model-domain pairs, plus outcome flips against a 16-bit rerun baseline.

**Key result:** 8-bit is equivalent to 16-bit in 20 of 24 pairs and 4-bit in 15 of 24. Seven and six of these are floor pairs, where success is below 1.25% at both precisions, so equivalence says little. 4-bit loses success in three pairs. Of the tasks solved at 16-bit, 13.5% fail at 8-bit and 20.8% at 4-bit, against 9.2% when 16-bit is simply rerun.

### RQ2 — How attempts fail
Finish status recorded by the harness, and malformed tool calls counted separately for successful and unsuccessful attempts. Friedman tests over the 24 pairs.

**Key result:** No failure type changes detectably with precision (*p* ≥ 0.10). Malformed tool calls occur in about 55% of unsuccessful and 20–22% of successful attempts at every precision.

### RQ3 — Success and energy
Paired energy, latency and memory comparisons, and a success-energy classification of each pair.

**Key result:** Energy per task falls by a median of 27.4% at 8-bit and 37.9% at 4-bit. With 4-bit, 12 pairs show no measurable loss of success, 4 lose success, 2 are inconclusive and 6 are at the floor.

### Earlier analyses
`rq1_tests.py`, `rq2_tests.py`, `rq3_tests.py` and `tost_equivalence.py` hold earlier analyses. Two of them should not be used for conclusions. `tost_equivalence.py` tests the median of differences in {-1, 0, +1} rather than the difference in success rate. The failure taxonomy in `rq2_tests.py` labels any failed attempt with one malformed call as "invalid format", whatever ended the episode.

### Deployment metrics — Latency, throughput, GPU memory
Derived from `runs.jsonl` timestamps and `resource_metrics.json` without rerunning experiments.

**Key result:** Q4_K_M reduces mean task wall-clock time by 32%, improves throughput by 28%, and cuts peak GPU memory by 41% vs BF16.

---

## Citation

If you use this package or build on the paper, please cite:

```bibtex
@inproceedings{binu2027precision,
  title     = {Do We Really Need Full Precision? Evaluating Energy-Performance Trade-offs in SLM-based Agentic Systems},
  author    = {Binu, Gautham and Tripathy, Arihant and Shukoor, Sona F. and S, Arathy and Lopez, Alvin Dominic and Shany, Aneetta Sara and Shahjahan, Dimple A. and Vaidhyanathan, Karthik},
  booktitle = {Proceedings of the International Conference on AI Engineering -- Software Engineering for AI (CAIN)},
  year      = {2027},
  note      = {To appear}
}
```

## Acknowledgments

This research was funded by the ANRF Prime Minister Early Career Research Grant (ANRF/ECRG/2024/003379/ENS).

## License

[Apache License 2.0](LICENSE). The agent and task code in `src/` builds on [AgentBench](https://github.com/THUDM/AgentBench).
