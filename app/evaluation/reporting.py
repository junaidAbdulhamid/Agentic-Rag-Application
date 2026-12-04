"""Aggregation and reports for one run directory.

    results.jsonl --aggregate()--> summary.json, comparison.csv, report.md

Aggregation uses the LATEST record per (question_id, system), so resumed
runs and re-executed failures never double count. Every number carries
its sample size; missing judge scores and undefined metrics are reported
as counts, never folded into averages as zeros.

Paired comparisons use only questions evaluated by BOTH systems, report
the mean per-question difference (B - A) with a seeded percentile
bootstrap CI, and never label a difference "significant". A CI that
excludes 0 on a small, single dataset is evidence for THIS dataset only.
"""

import csv
import io
import json
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from app.evaluation.agent_eval import agent_metrics, behaviour_metrics, success_of
from app.evaluation.answer_eval import JUDGES
from app.evaluation.runner import METADATA_FILE, RESULTS_FILE, read_records, write_json
from app.evaluation.stats import bootstrap_mean_ci, latency_summary, mean_of, rate

MIN_PAIRED_N = 10


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------

def load_pricing(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    models = data.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("pricing file needs a non-empty 'models' object")
    for name, price in models.items():
        for key in ("input_per_million", "output_per_million"):
            value = price.get(key)
            if not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"pricing for {name}: invalid {key}")
    return data


def price_for(model: str, pricing: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """Exact match, else the longest configured name the model starts with
    (provider names include dated suffixes, e.g. gpt-4.1-mini-2025-04-14)."""
    models = pricing["models"]
    if model in models:
        return models[model]
    matches = [name for name in models if model.startswith(name)]
    return models[max(matches, key=len)] if matches else None


def usage_cost(by_model: Dict[str, Dict[str, int]], complete: bool,
               pricing: Optional[Dict[str, Any]]) -> Optional[float]:
    """USD for one record's usage; None if unknown or unpriced."""
    if pricing is None or not complete:
        return None
    total = 0.0
    for model, usage in by_model.items():
        price = price_for(model, pricing)
        if price is None:
            return None
        total += usage["input_tokens"] / 1e6 * price["input_per_million"]
        total += usage["output_tokens"] / 1e6 * price["output_per_million"]
    return total


def _sum_known(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    known = [v for v in values if v is not None]
    return {"total": sum(known) if known else (0 if not values else None),
            "known": len(known), "unknown": len(values) - len(known)}


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def latest_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    latest: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for record in records:
        latest[(record["question_id"], record["system"])] = record
    return list(latest.values())


def _retrieval_means(records: List[Dict[str, Any]], which: str,
                     ks: Sequence[int]) -> Dict[str, Any]:
    rows = [r["retrieval"][which]["metrics"] for r in records
            if r["status"] == "completed" and r["answerable"]]
    keys = [f"{m}@{k}" for k in ks for m in ("precision", "recall", "hit")]
    out = {key: mean_of([row.get(key) for row in rows]) for key in keys}
    out["mrr"] = mean_of([row.get("rr") for row in rows])
    return out


def _judge_summary(records: List[Dict[str, Any]], name: str) -> Dict[str, Any]:
    results = [r["judges"].get(name) for r in records
               if r["status"] == "completed" and r["judges"].get(name)]
    ok = [j for j in results if j["status"] == "ok"]
    errors = sum(1 for j in results if j["status"] == "error")
    skipped: Dict[str, int] = {}
    for j in results:
        if j["status"] == "skipped":
            skipped[j["skip_reason"]] = skipped.get(j["skip_reason"], 0) + 1
    summary = {
        "mean_score": mean_of([j["score"] for j in ok], missing=errors),
        "pass_rate": rate(sum(1 for j in ok if j["passed"]), len(ok)),
        "evaluated": len(ok),
        "judge_errors": errors,
        "skipped": skipped,
    }
    if name == "citation":
        for part in ("grounding", "completeness"):
            summary[f"mean_{part}"] = mean_of(
                [j["scores"].get(part) for j in ok], missing=errors)
    return summary


def system_metrics(records: List[Dict[str, Any]], system: str,
                   max_retries: int, ks: Sequence[int],
                   pricing: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    done = [r for r in records if r["status"] == "completed"]
    answered = [r for r in done if not r["output"]["abstained"]]
    k = max(ks)

    citations = [r["citations"] for r in answered if r.get("citations")]
    metrics: Dict[str, Any] = {
        "counts": {
            "records": len(records),
            "completed": len(done),
            "errors": sum(1 for r in records if r["status"] == "error"),
            "not_run": sum(1 for r in records if r["status"] == "not_run"),
            "answered": len(answered),
            "abstained": len(done) - len(answered),
        },
        "retrieval_final": _retrieval_means(done, "final", ks),
        "behaviour": behaviour_metrics(records),
        "answer_quality": {name: _judge_summary(answered, name)
                           for name in JUDGES},
        "deterministic_citations": {
            "structural_valid_rate": rate(
                sum(1 for c in citations if c["structural_valid"]),
                len(citations)),
            "cited_evidence_precision": mean_of(
                [c["cited_evidence_precision"] for c in citations]),
            "evidence_citation_recall": mean_of(
                [c["evidence_citation_recall"] for c in citations]),
        },
    }

    if system == "agentic":
        metrics["retrieval_initial"] = _retrieval_means(done, "initial", ks)
        metrics["agent"] = agent_metrics(records, max_retries, k)
        rejected = [r["judges"].get("rejected_answer_faithfulness")
                    for r in done
                    if r["judges"].get("rejected_answer_faithfulness")]
        ok = [j for j in rejected if j["status"] == "ok"]
        metrics["agent"]["rejected_answer_faithfulness"] = {
            "mean_score": mean_of([j["score"] for j in ok],
                                  missing=len(rejected) - len(ok)),
            "judged_faithful": rate(sum(1 for j in ok if j["passed"]),
                                    len(ok)),
            "note": "judge's view of answers the citation validator "
                    "rejected; a high faithful share suggests over-rejection",
        }

    usages = [r["output"]["usage"] for r in done]
    overheads = [r["judge_overhead"] for r in done]
    metrics["performance"] = {
        "latency": latency_summary([r["output"]["latency_ms"] for r in done]),
        "llm_calls": mean_of([u["llm_calls"] for u in usages]),
        "llm_calls_total": sum(u["llm_calls"] for u in usages),
        "embedding_calls_total": sum(u["embedding_calls"] for u in usages),
        "input_tokens": _sum_known([u["input_tokens"] for u in usages]),
        "output_tokens": _sum_known([u["output_tokens"] for u in usages]),
        "cost_usd": _sum_known([
            usage_cost(u["by_model"], u["usage_complete"], pricing)
            for u in usages]),
        "cost_note": None if pricing else "no --pricing file: cost unknown",
        "embedding_tokens": "unknown (not reported via LangChain)",
    }
    metrics["judge_overhead"] = {
        "llm_calls_total": sum(o["llm_calls"] for o in overheads),
        "latency": latency_summary([o["latency_ms"] for o in overheads
                                    if o["llm_calls"]]),
        "input_tokens": _sum_known([o["input_tokens"] for o in overheads
                                    if o["llm_calls"]]),
        "output_tokens": _sum_known([o["output_tokens"] for o in overheads
                                     if o["llm_calls"]]),
        "cost_usd": _sum_known([
            usage_cost(o["by_model"], o["usage_complete"], pricing)
            for o in overheads if o["llm_calls"]]),
    }
    return metrics


# ---------------------------------------------------------------------------
# Paired comparisons
# ---------------------------------------------------------------------------

def _judge_score(name: str) -> Callable[[Dict[str, Any]], Optional[float]]:
    def get(record: Dict[str, Any]) -> Optional[float]:
        if record["status"] != "completed" or record["output"]["abstained"]:
            return None
        judge = record["judges"].get(name) or {}
        return judge.get("score") if judge.get("status") == "ok" else None
    return get


def _task_success(record: Dict[str, Any]) -> Optional[float]:
    if record["status"] != "completed":
        return None
    value = success_of(record)
    return None if value is None else float(value)


def _final_recall(k: int) -> Callable[[Dict[str, Any]], Optional[float]]:
    def get(record: Dict[str, Any]) -> Optional[float]:
        if record["status"] != "completed" or not record["answerable"]:
            return None
        return record["retrieval"]["final"]["metrics"].get(f"recall@{k}")
    return get


def _latency(record: Dict[str, Any]) -> Optional[float]:
    if record["status"] != "completed":
        return None
    return record["output"]["latency_ms"]


def paired_comparisons(records: List[Dict[str, Any]], systems: Sequence[str],
                       ks: Sequence[int]) -> List[Dict[str, Any]]:
    k = max(ks)
    extractors = {
        "task_success": _task_success,
        f"final_recall@{k}": _final_recall(k),
        "correctness_score": _judge_score("correctness"),
        "faithfulness_score": _judge_score("faithfulness"),
        "latency_ms": _latency,
    }
    by_system: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for record in records:
        by_system.setdefault(record["system"], {})[record["question_id"]] = record

    comparisons = []
    for a, b in combinations([s for s in systems if s in by_system], 2):
        for metric, get in extractors.items():
            diffs = []
            for qid, record_a in by_system[a].items():
                record_b = by_system[b].get(qid)
                if record_b is None:
                    continue
                va, vb = get(record_a), get(record_b)
                if va is not None and vb is not None:
                    diffs.append(vb - va)
            ci = bootstrap_mean_ci(diffs)
            if ci["n"] < MIN_PAIRED_N:
                reading = f"insufficient sample (n<{MIN_PAIRED_N})"
            elif ci["ci_low"] > 0 or ci["ci_high"] < 0:
                reading = "CI excludes 0 on this dataset (not a significance claim)"
            else:
                reading = "inconclusive: CI includes 0"
            comparisons.append({
                "system_a": a, "system_b": b, "metric": metric,
                "difference": "b - a",
                "b_better": sum(1 for d in diffs if d > 0),
                "a_better": sum(1 for d in diffs if d < 0),
                "ties": sum(1 for d in diffs if d == 0),
                **ci, "reading": reading,
            })
    return comparisons


# ---------------------------------------------------------------------------
# Summary + files
# ---------------------------------------------------------------------------

def aggregate(records: List[Dict[str, Any]], systems: Sequence[str],
              max_retries: int, ks: Sequence[int],
              pricing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    records = latest_records(records)

    def per_system(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            system: system_metrics([r for r in subset if r["system"] == system],
                                   system, max_retries, ks, pricing)
            for system in systems
            if any(r["system"] == system for r in subset)
        }

    slices = sorted({r["slice"] for r in records})
    return {
        "systems": list(systems),
        "questions": len({r["question_id"] for r in records}),
        "overall": per_system(records),
        "by_slice": {s: per_system([r for r in records if r["slice"] == s])
                     for s in slices},
        "paired_comparisons": paired_comparisons(records, systems, ks),
        "notes": [
            "LLM judge scores are estimates; calibrate against human labels.",
            "Answer-quality scores cover answered outputs only; abstention "
            "is measured separately.",
            "Retrieval metrics are undefined (excluded) for unanswerable "
            "questions.",
            "Token and cost totals include only records with complete "
            "provider usage; see 'unknown' counts.",
        ],
    }


def _value(entry: Any) -> Optional[float]:
    if isinstance(entry, dict):
        for key in ("value", "mean", "total", "p50_ms"):
            if key in entry:
                return entry[key]
    return entry if isinstance(entry, (int, float)) else None


def _n(entry: Any) -> Optional[int]:
    if isinstance(entry, dict):
        for key in ("denominator", "n", "known"):
            if key in entry:
                return entry[key]
    return None


def headline_rows(metrics: Dict[str, Any], ks: Sequence[int]) -> List[Tuple[str, Any]]:
    k = max(ks)
    rows = [
        ("completed", metrics["counts"]["completed"]),
        ("errors", metrics["counts"]["errors"]),
        ("not_run", metrics["counts"]["not_run"]),
        (f"final_precision@{k}", metrics["retrieval_final"][f"precision@{k}"]),
        (f"final_recall@{k}", metrics["retrieval_final"][f"recall@{k}"]),
        (f"final_hit@{k}", metrics["retrieval_final"][f"hit@{k}"]),
        ("final_mrr", metrics["retrieval_final"]["mrr"]),
        ("task_success_rate", metrics["behaviour"]["task_success_rate"]),
        ("correct_abstention_rate", metrics["behaviour"]["correct_abstention_rate"]),
        ("false_abstention_rate", metrics["behaviour"]["false_abstention_rate"]),
        ("operational_error_rate", metrics["behaviour"]["operational_error_rate"]),
    ]
    for name in JUDGES:
        rows.append((f"{name}_mean_score",
                     metrics["answer_quality"][name]["mean_score"]))
        rows.append((f"{name}_judge_errors",
                     metrics["answer_quality"][name]["judge_errors"]))
    rows += [
        ("structural_citation_valid_rate",
         metrics["deterministic_citations"]["structural_valid_rate"]),
        ("cited_evidence_precision",
         metrics["deterministic_citations"]["cited_evidence_precision"]),
        ("latency_p50_ms", metrics["performance"]["latency"]["p50_ms"]),
        ("latency_p95_ms", metrics["performance"]["latency"]["p95_ms"]),
        ("llm_calls_mean", metrics["performance"]["llm_calls"]),
        ("input_tokens_total", metrics["performance"]["input_tokens"]),
        ("output_tokens_total", metrics["performance"]["output_tokens"]),
        ("cost_usd_total", metrics["performance"]["cost_usd"]),
        ("judge_llm_calls_total", metrics["judge_overhead"]["llm_calls_total"]),
    ]
    agent = metrics.get("agent")
    if agent:
        initial = metrics["retrieval_initial"]
        rows += [
            (f"initial_recall@{k}", initial[f"recall@{k}"]),
            ("retry_frequency", agent["retry_frequency"]),
            ("retry_recovery_rate_internal", agent["retry_recovery_rate"]),
            ("retrieval_recall_delta_after_retry",
             agent["retrieval_improvement_after_retry"]["mean_recall_delta"]),
            ("citation_rejection_rate", agent["citation_rejection_rate"]),
            ("retry_budget_compliance", agent["retry_budget_compliance"]),
        ]
    return rows


def comparison_csv(summary: Dict[str, Any], ks: Sequence[int]) -> str:
    systems = summary["systems"]
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["scope", "metric"]
                    + [f"{s}_{c}" for s in systems for c in ("value", "n")])
    scopes = [("overall", summary["overall"])] + [
        (f"slice:{name}", data) for name, data in summary["by_slice"].items()]
    for scope, data in scopes:
        ordered: Dict[str, Dict[str, Any]] = {}
        for system in systems:
            if system in data:
                for metric, entry in headline_rows(data[system], ks):
                    ordered.setdefault(metric, {})[system] = entry
        for metric, entries in ordered.items():
            row = [scope, metric]
            for system in systems:
                entry = entries.get(system)
                value = _value(entry)
                row += ["" if value is None else round(value, 4)
                        if isinstance(value, float) else value,
                        "" if _n(entry) is None else _n(entry)]
            writer.writerow(row)
    return buffer.getvalue()


def _fmt(entry: Any) -> str:
    value = _value(entry)
    if value is None:
        return "n/a"
    text = f"{value:.3f}" if isinstance(value, float) else str(value)
    n = _n(entry)
    return f"{text} (n={n})" if n is not None else text


def report_markdown(summary: Dict[str, Any], metadata: Dict[str, Any],
                    ks: Sequence[int]) -> str:
    systems = [s for s in summary["systems"] if s in summary["overall"]]
    lines = [
        f"# Evaluation report {metadata.get('run_id', '')}",
        "",
        f"- Dataset: {metadata['dataset']['path']} v"
        f"{metadata['dataset']['version']} (sha256 "
        f"{metadata['dataset']['sha256'][:12]}), corpus "
        f"{metadata['dataset']['corpus_version']}",
        f"- Git: {metadata['git'].get('commit')} "
        f"(dirty={metadata['git'].get('dirty')})",
        f"- Judges: {'on, model ' + str(metadata['judges']['model']) if metadata['judges']['enabled'] else 'off (deterministic only)'}",
        f"- Questions: {summary['questions']}",
        "",
        "## Overall",
        "",
        "| metric | " + " | ".join(systems) + " |",
        "|---|" + "---|" * len(systems),
    ]
    rows: Dict[str, Dict[str, Any]] = {}
    for system in systems:
        for metric, entry in headline_rows(summary["overall"][system], ks):
            rows.setdefault(metric, {})[system] = entry
    for metric, entries in rows.items():
        lines.append(f"| {metric} | "
                     + " | ".join(_fmt(entries.get(s)) for s in systems) + " |")

    lines += ["", "## Paired comparisons (b - a, 95% bootstrap CI)", "",
              "| a | b | metric | n | mean diff | CI | b>a / a>b / tie | reading |",
              "|---|---|---|---|---|---|---|---|"]
    for c in summary["paired_comparisons"]:
        ci = ("n/a" if c["ci_low"] is None
              else f"[{c['ci_low']:.3f}, {c['ci_high']:.3f}]")
        mean = "n/a" if c["mean_difference"] is None \
            else f"{c['mean_difference']:.3f}"
        lines.append(
            f"| {c['system_a']} | {c['system_b']} | {c['metric']} | {c['n']} "
            f"| {mean} | {ci} | {c['b_better']}/{c['a_better']}/{c['ties']} "
            f"| {c['reading']} |")

    lines += ["", "## Notes", ""] + [f"- {n}" for n in summary["notes"]]
    lines += [f"- {n}" for n in metadata.get("known_differences", [])]
    return "\n".join(lines) + "\n"


def write_reports(run_dir: Path, pricing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    metadata = json.loads((run_dir / METADATA_FILE).read_text(encoding="utf-8"))
    records = read_records(run_dir / RESULTS_FILE)
    ks = metadata["metrics"]["ks"]
    summary = aggregate(
        records, metadata["selection"]["systems"],
        metadata["config"]["agent"]["max_retrieval_retries"], ks, pricing)
    summary["run_id"] = metadata["run_id"]
    summary["pricing_applied"] = pricing is not None
    write_json(run_dir / "summary.json", summary)
    (run_dir / "comparison.csv").write_text(comparison_csv(summary, ks),
                                            encoding="utf-8")
    (run_dir / "report.md").write_text(report_markdown(summary, metadata, ks),
                                       encoding="utf-8")
    return summary
