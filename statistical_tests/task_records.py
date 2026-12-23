"""
task_records.py
===============
Single source of task-level data for the paper: one row per task attempt
(216 runs, 40,662 attempts of 753 tasks), including attempts that ended in a
system error. System errors are unsuccessful attempts (success = 0).

Columns
-------
model, size, quant, domain, run, task_index
success     1 if the environment reward is positive, else 0
score       environment reward (0 for system errors)
outcome     how the attempt ended, taken from the harness's recorded status:
            success | turn limit | wrong result | invalid action | task error
            | timeout | other system error
malformed   at least one assistant message had no tool call, or a tool call
            whose arguments were empty or unparseable. Recorded for successful
            and unsuccessful attempts alike. `finish_action` takes no
            arguments, so an empty call to it is valid. Includes empty_answer.
empty_answer  DB only: the attempt ended with an empty final answer that does
            not follow a data-modifying statement. src/client/task.py submits
            this answer when the model still has no valid tool call after the
            retry. An empty answer that the model wrote itself looks the same.
            After a data-modifying statement the client always submits an empty
            answer, because the task is then scored on the table contents.
distinct_msgs  assistant messages in the transcript. The client logs each
            distinct message once and builds the next prompt from that log, so
            this is NOT the number of turns: repeated messages are collapsed.
looped      turn-limit attempts whose transcript has fewer assistant messages
            than the domain's round limit, i.e. at least one was repeated.

`timeout` is error.jsonl's AGENT_FAILED: three consecutive 120 s request
timeouts in src/client/agents/http_agent.py.
"""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT / "new_outputs"

QUANTS = ["bf16", "q8_0", "q4_k_m"]
ROUND_LIMIT = {"os": 8, "dbbench": 15, "webshop": 20, "alfworld": 20}
KEYS = ["model", "size", "domain", "quant", "run", "task_index"]
OUTCOMES = ["turn limit", "wrong result", "invalid action", "task error",
            "timeout", "other system error"]
_STATUS = {"task limit reached": "turn limit", "completed": "wrong result",
           "agent invalid action": "invalid action", "task error": "task error"}
_NAME = re.compile(
    r"_-?\s*(?:ollama-)?(deepseek-r1-qwen|ministral3|qwen3)-(\d+(?:\.\d+)?b)-"
    r"(?:reasoning-|t-)?(q4_k_ms?|q8_0|bf16|f16)-(run\d)$")


def _bad_call(call: dict) -> bool:
    fn = call.get("function", {})
    if fn.get("name") == "finish_action":
        return False
    args = fn.get("arguments")
    try:
        args = json.loads(args) if isinstance(args, str) else args
    except ValueError:
        return True
    return not isinstance(args, dict) or not args


_MODIFIES = ("UPDATE", "INSERT", "DELETE", "CREATE", "DROP", "ALTER", "REPLACE", "TRUNCATE")


def _args(msg: dict) -> tuple[str, dict]:
    fn = (msg.get("tool_calls") or [{}])[0].get("function", {})
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except ValueError:
        args = {}
    return fn.get("name") or "", args if isinstance(args, dict) else {}


def _empty_answer(msgs: list[dict]) -> bool:
    if not msgs or _args(msgs[-1]) != ("commit_final_answer", {"answers": [""]}):
        return False
    name, args = _args(msgs[-2]) if len(msgs) > 1 else ("", {})
    query = str(args.get("query", "")).lstrip().upper()
    return not (name == "execute_sql" and query.startswith(_MODIFIES))


def _read_run(folder: Path) -> list[dict]:
    match = _NAME.search(folder.name)
    logs = list(folder.glob("*/*/runs.jsonl"))
    if not match or not logs:
        return []
    model, size, quant, run = match.groups()
    quant = {"f16": "bf16", "q4_k_ms": "q4_k_m"}.get(quant, quant)
    domain = logs[0].parent.name.replace("-std", "")
    base = {"folder": folder.name, "model": model, "size": size.upper(),
            "domain": domain, "quant": quant, "run": run}
    rows = []
    for name in ("runs.jsonl", "error.jsonl"):
        path = logs[0].parent / name
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in filter(str.strip, f):
                rec = json.loads(line)
                res = (rec.get("output") or {}).get("result")
                res = res if isinstance(res, dict) else {}
                score = (res.get("metrics") or {}).get("score")
                score = float(score if score is not None else res.get("reward") or 0)
                msgs = [m for m in res.get("messages") or [] if m["role"] == "assistant"]
                if name == "error.jsonl" or not res:
                    outcome = ("timeout" if rec.get("error") == "AGENT_FAILED"
                               else "other system error")
                else:
                    outcome = "success" if score > 0 else _STATUS[res["status"]]
                rows.append({
                    **base, "task_index": rec["index"], "score": score,
                    "success": int(score > 0), "outcome": outcome,
                    "malformed": _empty_answer(msgs) or any(
                        not m.get("tool_calls") or any(map(_bad_call, m["tool_calls"]))
                        for m in msgs),
                    "empty_answer": _empty_answer(msgs),
                    "distinct_msgs": len(msgs),
                    "looped": outcome == "turn limit" and len(msgs) < ROUND_LIMIT[domain],
                    "timestamp_ms": (rec.get("time") or {}).get("timestamp"),
                })
    return rows


def load_task_records() -> pd.DataFrame:
    folders = [p for p in OUTPUTS_DIR.iterdir() if p.is_dir()]
    with ProcessPoolExecutor(6) as pool:
        df = pd.DataFrame([r for rows in pool.map(_read_run, folders, chunksize=8)
                           for r in rows])
    # An aborted run (7 ALFWorld tasks) shares its label with the full rerun.
    df["_n"] = df.groupby("folder")["task_index"].transform("size")
    df = (df.sort_values(["_n", "folder"], ascending=[False, True])
            .drop_duplicates(KEYS).drop(columns="_n").reset_index(drop=True))
    assert len(df) == 40662, f"expected 40,662 attempts, found {len(df)}"
    return df


if __name__ == "__main__":
    d = load_task_records()
    errors = d.outcome.isin(["timeout", "other system error"]).sum()
    print(f"attempts {len(d):,}; system errors {errors:,}; "
          f"completed without system error {len(d) - errors:,}")
