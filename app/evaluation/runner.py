"""Sequential evaluation runner.

    for example in selected examples:          (dataset order)
        for system in selected systems:        (interleaved: time-of-day
                                                drift hits all systems)
            new Session  -> adapter.run(question only)   [system telemetry]
            retrieval metrics (initial / per attempt / final)
            deterministic citation checks
            judges (optional, paid)                      [judge overhead]
            append one JSON line to results.jsonl, flush + fsync

Guarantees
----------
- One fresh SQLAlchemy Session per execution, closed afterwards; sessions
  are never shared (and execution is sequential).
- A failing execution is recorded as status="error" and the run goes on.
- Every completed unit is on disk before the next one starts, so an
  interrupted run loses at most the unit in flight. `--resume` skips
  units already completed; `report` rebuilds the summary from disk.
- Budget: the worst-case number of LLM calls is computed before anything
  runs and the run is refused if it exceeds max_llm_calls. During the run,
  a unit only starts if its worst case still fits; otherwise it is
  recorded as status="not_run" (reason "budget").
"""

import json
import logging
import os
import platform
import subprocess
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from app.evaluation.answer_eval import (
    JUDGES,
    deterministic_citations,
    max_judge_calls,
    run_judges,
)
from app.evaluation.datasets import LoadedDataset, corpus_fingerprint, select_examples
from app.evaluation.judges import JUDGE_RUBRIC_VERSION, JudgeSuite
from app.evaluation.retrieval_eval import DEFAULT_KS, EvidenceIndex, evaluate_retrieval
from app.evaluation.schemas import EvaluationOutput, GoldenExample, SYSTEMS

logger = logging.getLogger(__name__)

RESULTS_FILE = "results.jsonl"
METADATA_FILE = "metadata.json"


class BudgetExceeded(RuntimeError):
    """The planned worst-case LLM calls exceed the configured budget."""


def worst_case_system_calls(system: str, max_retries: int) -> int:
    """Upper bound on application-level LLM calls for one execution."""
    if system == "agentic":
        # (R+1) evaluations + R rewrites + 1 generation + 1 grounding check
        return 2 * max_retries + 3
    return 1  # one generation


@dataclass
class RunOptions:
    systems: List[str]
    slices: Optional[List[str]] = None
    limit: Optional[int] = None
    include_drafts: bool = False
    judges_enabled: bool = True
    judge_model: Optional[str] = None
    max_llm_calls: int = 600
    ks: Tuple[int, ...] = DEFAULT_KS

    def __post_init__(self) -> None:
        unknown = [s for s in self.systems if s not in SYSTEMS]
        if unknown or not self.systems:
            raise ValueError(f"systems must be a non-empty subset of {SYSTEMS}")
        if len(set(self.systems)) != len(self.systems):
            raise ValueError("duplicate systems")
        if self.max_llm_calls < 0:
            raise ValueError("max_llm_calls must be >= 0")


@dataclass
class RunPlan:
    examples: List[GoldenExample]
    units: List[Tuple[GoldenExample, str]]
    worst_case_system_calls: int
    worst_case_judge_calls: int

    @property
    def worst_case_llm_calls(self) -> int:
        return self.worst_case_system_calls + self.worst_case_judge_calls

    def describe(self) -> Dict[str, Any]:
        return {
            "questions": len(self.examples),
            "units": len(self.units),
            "worst_case_system_llm_calls": self.worst_case_system_calls,
            "worst_case_judge_llm_calls": self.worst_case_judge_calls,
            "worst_case_llm_calls": self.worst_case_llm_calls,
        }


def build_plan(loaded: LoadedDataset, options: RunOptions,
               max_retries: int) -> RunPlan:
    examples = select_examples(loaded.dataset, options.slices, options.limit,
                               options.include_drafts)
    units = [(example, system) for example in examples
             for system in options.systems]
    system_calls = sum(worst_case_system_calls(s, max_retries) for _, s in units)
    judge_calls = sum(max_judge_calls(s) for _, s in units) \
        if options.judges_enabled else 0
    return RunPlan(examples, units, system_calls, judge_calls)


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def git_state(cwd: Optional[Path] = None) -> Dict[str, Any]:
    def run(*args: str) -> Optional[str]:
        try:
            return subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True,
                timeout=10, check=True).stdout.strip()
        except Exception:
            return None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"commit": commit,
            "dirty": None if status is None else bool(status)}


def settings_snapshot(settings, judge_model: Optional[str]) -> Dict[str, Any]:
    """Configuration that affects results (no secrets, no URLs)."""
    return {
        "models": {
            "generation": settings.LLM_MODEL,
            "agent_evaluator": settings.EVALUATOR_MODEL or settings.LLM_MODEL,
            "judge": judge_model,
            "embedding": settings.EMBEDDING_MODEL,
            "embedding_dimensions": settings.EMBEDDING_DIMENSIONS,
            "reranker": settings.RERANKER_MODEL,
        },
        "chunking": {"chunk_size": settings.CHUNK_SIZE,
                     "chunk_overlap": settings.CHUNK_OVERLAP},
        "retrieval": {
            "vector_top_k": settings.TOP_K,
            "semantic_top_k": settings.SEMANTIC_TOP_K,
            "keyword_top_k": settings.KEYWORD_TOP_K,
            "fusion_top_k": settings.FUSION_TOP_K,
            "rerank_top_k": settings.RERANK_TOP_K,
            "rrf_k": settings.RRF_K,
            "reranker_max_length": settings.RERANKER_MAX_LENGTH,
        },
        "agent": {
            "max_retrieval_retries": settings.MAX_RETRIEVAL_RETRIES,
            "request_deadline_seconds": settings.REQUEST_DEADLINE_SECONDS,
        },
        "openai": {"timeout_seconds": settings.OPENAI_TIMEOUT_SECONDS,
                   "max_retries": settings.OPENAI_MAX_RETRIES},
    }


def known_differences(settings, systems: Sequence[str]) -> List[str]:
    notes = []
    if "vector" in systems:
        notes.append(
            f"vector passes TOP_K={settings.TOP_K} chunks ranked by cosine "
            "similarity only; hybrid and agentic pass RERANK_TOP_K="
            f"{settings.RERANK_TOP_K} reranked chunks.")
        if settings.TOP_K != settings.RERANK_TOP_K:
            notes.append(
                "WARNING: TOP_K != RERANK_TOP_K, so the generator sees a "
                "different number of chunks per architecture.")
    if "agentic" in systems:
        notes.append(
            "agentic may retrieve up to MAX_RETRIEVAL_RETRIES+1 times, "
            "rejects answers that fail citation validation, and uses "
            "additional LLM judgment calls; vector/hybrid return the "
            "generator's answer unvalidated.")
    return notes


# ---------------------------------------------------------------------------
# Per-unit evaluation
# ---------------------------------------------------------------------------

def evaluate_unit(example: GoldenExample, output: EvaluationOutput,
                  index: EvidenceIndex, suite: Optional[JudgeSuite],
                  ks: Sequence[int], run_id: str) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "run_id": run_id,
        "question_id": example.id,
        "slice": example.slice,
        "answerable": example.answerable,
        "system": output.system,
        "status": "completed" if output.ok else "error",
        "output": output.persisted(),
        "retrieval": None,
        "citations": None,
        "judges": {},
        "judge_overhead": {"llm_calls": 0, "input_tokens": 0,
                           "output_tokens": 0, "latency_ms": 0.0,
                           "usage_complete": True, "by_model": {}},
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    if output.ok:
        per_attempt = [
            dict(evaluate_retrieval(example, attempt.documents, index, ks),
                 attempt=attempt.attempt)
            for attempt in output.attempts
        ]
        empty = dict(evaluate_retrieval(example, [], index, ks), attempt=0)
        record["retrieval"] = {
            "initial": per_attempt[0] if per_attempt else empty,
            "final": per_attempt[-1] if per_attempt else empty,
            "per_attempt": per_attempt,
        }
        record["citations"] = deterministic_citations(example, output, index)

    judges = run_judges(example, output, suite)
    record["judges"] = {name: result.model_dump(mode="json")
                        for name, result in judges.items()}
    overhead = record["judge_overhead"]
    for result in judges.values():
        if result.status == "skipped":
            continue
        overhead["llm_calls"] += result.llm_calls
        overhead["latency_ms"] = round(overhead["latency_ms"]
                                       + (result.latency_ms or 0.0), 1)
        if result.input_tokens is None or result.output_tokens is None:
            overhead["usage_complete"] = False
        else:
            overhead["input_tokens"] += result.input_tokens
            overhead["output_tokens"] += result.output_tokens
        for model, usage in result.by_model.items():
            totals = overhead["by_model"].setdefault(
                model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
            for key in totals:
                totals[key] += usage.get(key, 0)
    if not overhead["usage_complete"]:
        overhead["input_tokens"] = overhead["output_tokens"] = None
    return record


def not_run_record(example: GoldenExample, system: str, run_id: str,
                   reason: str) -> Dict[str, Any]:
    return {
        "run_id": run_id, "question_id": example.id, "slice": example.slice,
        "answerable": example.answerable, "system": system,
        "status": "not_run", "not_run_reason": reason,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }


def append_record(path: Path, record: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_records(path: Path) -> List[Dict[str, Any]]:
    """All parseable records; a torn final line (crash) is ignored."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("Skipping unreadable line in %s", path.name)
    return records


def write_json(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False,
                              sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

@dataclass
class EvaluationRunner:
    loaded: LoadedDataset
    adapters: Dict[str, Any]
    session_factory: Callable[[], Any]
    evidence_index: EvidenceIndex
    options: RunOptions
    settings: Any
    judge_suite: Optional[JudgeSuite] = None
    progress: Callable[[str], None] = field(default=lambda message: None)

    @property
    def max_retries(self) -> int:
        return self.settings.MAX_RETRIEVAL_RETRIES

    def plan(self) -> RunPlan:
        return build_plan(self.loaded, self.options, self.max_retries)

    def metadata(self, run_id: str, plan: RunPlan,
                 extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        dataset = self.loaded.dataset
        return {
            "run_id": run_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "git": git_state(self.loaded.base_dir),
            "python": platform.python_version(),
            "dataset": {
                "path": self.loaded.path.name,
                "version": dataset.dataset_version,
                "sha256": self.loaded.sha256,
                "corpus_version": dataset.corpus.corpus_version,
                "corpus_fingerprint": corpus_fingerprint(dataset, self.settings),
                "documents": {d.doc_id: d.sha256 for d in dataset.corpus.documents},
            },
            "selection": {
                "systems": self.options.systems,
                "slices": self.options.slices,
                "limit": self.options.limit,
                "include_drafts": self.options.include_drafts,
                "question_ids": [e.id for e in plan.examples],
            },
            "config": settings_snapshot(
                self.settings,
                self.options.judge_model if self.options.judges_enabled
                else None),
            "judges": {
                "enabled": self.options.judges_enabled,
                "model": self.options.judge_model,
                "rubric_version": JUDGE_RUBRIC_VERSION,
                "judges": list(JUDGES),
            },
            "metrics": {"ks": list(self.options.ks)},
            "budget": {"max_llm_calls": self.options.max_llm_calls,
                       **plan.describe()},
            "known_differences": known_differences(self.settings,
                                                   self.options.systems),
            "measurement_notes": [
                "Latency is wall-clock time of adapter.run() (retrieval, "
                "reranking, generation, and agent steps), excluding judges.",
                "The cross-encoder is loaded before timing starts (warm-up); "
                "OpenAI client connection setup is included in the first "
                "measured call.",
                "Executions are sequential; latency includes OpenAI network "
                "time and retries.",
            ],
            **(extra or {}),
        }

    def run(self, run_dir: Path, resume: bool = False,
            extra_metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        plan = self.plan()
        if plan.worst_case_llm_calls > self.options.max_llm_calls:
            raise BudgetExceeded(
                f"Worst case {plan.worst_case_llm_calls} LLM calls exceeds "
                f"--max-llm-calls {self.options.max_llm_calls}. Reduce "
                "--limit/--systems, use --deterministic-only, or raise the "
                "budget.")

        run_dir.mkdir(parents=True, exist_ok=True)
        results_path = run_dir / RESULTS_FILE
        metadata_path = run_dir / METADATA_FILE

        done: set = set()
        if resume:
            previous = json.loads(metadata_path.read_text(encoding="utf-8"))
            if previous["dataset"]["sha256"] != self.loaded.sha256:
                raise ValueError("Cannot resume: the dataset file changed.")
            run_id = previous["run_id"]
            metadata = previous
            metadata.setdefault("resumed_at", []).append(
                datetime.now(timezone.utc).isoformat())
            done = {(r["question_id"], r["system"])
                    for r in read_records(results_path)
                    if r["status"] == "completed"}
        else:
            if results_path.exists():
                raise FileExistsError(f"{results_path} already exists")
            run_id = run_dir.name
            metadata = self.metadata(run_id, plan, extra_metadata)
        metadata["status"] = "running"
        write_json(metadata_path, metadata)

        calls_used = 0
        counts = {"completed": 0, "error": 0, "not_run": 0, "skipped": 0}
        for position, (example, system) in enumerate(plan.units, start=1):
            if (example.id, system) in done:
                counts["skipped"] += 1
                continue
            worst = worst_case_system_calls(system, self.max_retries) + (
                max_judge_calls(system) if self.options.judges_enabled else 0)
            if calls_used + worst > self.options.max_llm_calls:
                append_record(results_path, not_run_record(
                    example, system, run_id, "budget"))
                counts["not_run"] += 1
                continue

            output = self._execute(example, system)
            record = evaluate_unit(example, output, self.evidence_index,
                                   self.judge_suite, self.options.ks, run_id)
            calls_used += output.usage.llm_calls
            calls_used += record["judge_overhead"]["llm_calls"]
            append_record(results_path, record)
            counts[record["status"]] += 1
            self.progress(
                f"[{position}/{len(plan.units)}] {example.id} {system}: "
                f"{record['status']}"
                + (" (abstained)" if output.ok and output.abstained else ""))

        metadata["status"] = "finished"
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        metadata["counts"] = counts
        metadata["llm_calls_used_this_session"] = calls_used
        write_json(metadata_path, metadata)
        return metadata

    def _execute(self, example: GoldenExample, system: str) -> EvaluationOutput:
        """Run one system on one question in its own Session."""
        adapter = self.adapters[system]
        try:
            with self.session_factory() as db:
                # Only the question text crosses this boundary.
                return adapter.run(example.id, example.question, db)
        except Exception as error:  # e.g. session could not be opened
            from app.evaluation.adapters import error_info

            return EvaluationOutput(system=system, question_id=example.id,
                                    error=error_info(error))
