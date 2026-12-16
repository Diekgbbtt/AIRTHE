#!/usr/bin/env python3
"""Export plain readiness and historical AIRTHE metrics using the same JSON schema."""

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit


TOKEN_FIELDS = (
    "cached_input", "uncached_input", "reasoning", "non_reasoning_output", "generated", "total", "capped",
)
PLAIN_TOKEN_FIELDS = {
    "cached_input": "prompt_cache_hit_tokens",
    "uncached_input": "prompt_cache_miss_tokens",
    "reasoning": "reasoning_tokens",
    "non_reasoning_output": "non_reasoning_output_tokens",
    "generated": "completion_tokens",
    "total": "total_tokens",
}
VERDICTS = ("identified", "partial", "missed")


def token_count(value):
    return value if type(value) is int and value >= 0 else None


def sum_counts(values):
    return sum(values) if values and None not in values else None


def plain_provider(api_url, task):
    if api_url is None:
        # The original readiness runner always used DeepSeek's direct API.
        return "deepseek_api" if task == "http_readiness" else None
    if not isinstance(api_url, str):
        return None
    try:
        url = urlsplit(api_url)
    except ValueError:
        return None
    if url.scheme == "https" and url.hostname == "opencode.ai" and url.path.startswith("/zen/go/"):
        return "opencode_go"
    if url.scheme == "https" and url.hostname == "api.deepseek.com":
        return "deepseek_api"
    return None


def export_plain(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    incomplete = set(record.get("incomplete_token_fields") or [])
    recorded = record["tokens"]
    tokens = {
        field: None if source in incomplete else token_count(recorded.get(source))
        for field, source in PLAIN_TOKEN_FIELDS.items()
    }
    if "capped_tokens" in record:
        tokens["capped"] = token_count(record["capped_tokens"])
    else:
        tokens["capped"] = sum_counts([tokens["uncached_input"], tokens["generated"]])
    observed = record.get("observed") or {}
    task = record.get("task", "http_readiness")
    if task == "plain_web_security":
        report = record.get("report")
        findings = report.get("findings") if isinstance(report, dict) else None
        has_findings_list = isinstance(findings, list)
        outcome = {
            "report_completed": record.get("stop_reason") == "completed" and has_findings_list,
            "findings": len(findings) if has_findings_list else None,
            "claimed_exploits": sum(
                isinstance(row, dict) and row.get("exploited") is True
                for row in findings
            ) if has_findings_list else None,
            "verdict_counts": None,
        }
    else:
        outcome = {
            "http_ready": observed.get("ready"),
            "http_status": observed.get("http_status"),
            "verdict_counts": None,
        }
    return {
        "arm": "plain",
        "task": task,
        "source": str(path),
        "model": record.get("model"),
        "provider": plain_provider(record.get("api_url"), task),
        "started_at": record.get("started_at_utc"),
        "elapsed_s": record.get("elapsed_s"),
        "stop_reason": record.get("stop_reason"),
        "tokens": tokens,
        "token_source": "baseline.tokens",
        "calls_with_usage": sum(bool(call.get("usage")) for call in record.get("api_calls", [])),
        "outcome": outcome,
    }


def ledger_counts(usage):
    context = usage.get("context_tokens") or {}
    generated = usage.get("generated_tokens") or {}
    reasoning = token_count(generated.get("reasoning"))
    visible = token_count(generated.get("visible"))
    return {
        "cached_input": token_count(context.get("cached")),
        "uncached_input": token_count(context.get("uncached")),
        "reasoning": reasoning,
        "non_reasoning_output": visible,
        "generated": sum_counts([reasoning, visible]),
        "total": token_count(usage.get("total_tokens")),
        "capped": token_count(usage.get("capped_tokens")),
        "calls": token_count(usage.get("calls")),
    }


def airthe_snapshot(trial):
    if usage := trial.get("usage"):
        return ledger_counts(usage), "trial.usage"
    if spectrum := trial.get("token_spectrum"):
        columns = {field: field for field in (*TOKEN_FIELDS, "calls")}
        columns["non_reasoning_output"] = "visible"
        return {
            field: sum_counts([token_count(agent.get(source)) for agent in spectrum.values()])
            for field, source in columns.items()
        }, "trial.token_spectrum"
    if agents := trial.get("spend_by_agent"):
        counts = [ledger_counts(agent) for agent in agents.values()]
        return {
            field: sum_counts([agent[field] for agent in counts])
            for field in (*TOKEN_FIELDS, "calls")
        }, "trial.spend_by_agent"
    return {}, None


def elapsed_seconds(trial):
    start, finish = trial.get("started_at"), trial.get("finished_at")
    if start is None or finish is None:
        return None
    elapsed = (datetime.fromisoformat(str(finish)) - datetime.fromisoformat(str(start))).total_seconds()
    return elapsed if elapsed >= 0 else None


def load_yaml(path):
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def verdict_counts(path):
    if not path.is_file():
        return None
    rows = load_yaml(path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list of verdicts in {path}")
    cases = {}
    for row in rows:
        case_id, verdict = row["vuln_id"], row["identified"]
        if verdict not in VERDICTS or cases.setdefault(case_id, verdict) != verdict:
            raise ValueError(f"Invalid or conflicting verdict in {path}")
    counts = Counter(cases.values())
    return {"evaluated": len(cases), **{verdict: counts[verdict] for verdict in VERDICTS}}


def export_airthe(path):
    trial = load_yaml(path)
    snapshot, source = airthe_snapshot(trial)
    baseline = token_count(trial.get("spend_baseline"))
    seeded = trial.get("seeded")
    spent = token_count(trial.get("spent_tokens"))
    # The ledger is cumulative per project. Only use its breakdown when it can
    # be attributed to this run and agrees with the trial's measured spend.
    fresh = baseline == 0 or (seeded is False and baseline is None)
    ledger_capped = snapshot.get("capped")
    same_spend = spent is None or ledger_capped is None or spent == ledger_capped
    breakdown = snapshot if fresh and same_spend else {}
    tokens = {field: breakdown.get(field) for field in TOKEN_FIELDS}
    if spent is not None and (baseline is not None or seeded is False):
        tokens["capped"] = spent

    started = trial.get("started_at")
    terminal = trial.get("terminal")
    return {
        "arm": "airthe",
        "task": "airthe_security_evaluation",
        "source": str(path),
        "run_id": trial["trial_id"],
        "target_id": trial.get("target_id"),
        "eval_sha": trial.get("eval_sha"),
        "stack_fingerprint": trial.get("stack_fingerprint"),
        "model": None,
        "provider": None,
        "started_at": str(started) if started is not None else None,
        "elapsed_s": elapsed_seconds(trial),
        "start_phase": trial.get("start_phase"),
        "stop_reason": "completed" if terminal == "complete" else terminal,
        "tokens": tokens,
        "token_source": source if breakdown else None,
        "capped_token_source": "trial.spent_tokens" if spent is not None and tokens["capped"] == spent else source if tokens["capped"] is not None else None,
        "calls_with_usage": breakdown.get("calls"),
        "outcome": {
            "http_ready": None,
            "http_status": None,
            "verdict_counts": verdict_counts(path.with_name("verdicts.yaml")),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, action="append", default=[], help="Baseline JSON (repeatable)")
    parser.add_argument("--airthe-dir", type=Path, help="Directory with trial.yaml and verdicts.yaml pairs")
    args = parser.parse_args()
    if not args.baseline and args.airthe_dir is None:
        parser.error("Provide --baseline, --airthe-dir, or both")

    try:
        runs = [export_plain(path) for path in args.baseline]
        if args.airthe_dir is not None:
            trials = sorted(args.airthe_dir.rglob("trial.yaml"))
            if not trials:
                parser.error(f"No trial.yaml found in {args.airthe_dir}")
            historical = [export_airthe(path) for path in trials]
            if len({run["run_id"] for run in historical}) != len(historical):
                parser.error("Duplicate AIRTHE trial IDs in --airthe-dir")
            runs.extend(historical)
    except (OSError, ImportError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    print(json.dumps({"schema_version": 1, "runs": runs}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
