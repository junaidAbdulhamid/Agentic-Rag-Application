"""Offline benchmark: vector vs hybrid vs agentic RAG.

Free (no network, no DB writes):
    python scripts/run_evaluation.py validate
    python scripts/run_evaluation.py run --limit 5            # dry run: plan only
    python scripts/run_evaluation.py report eval_results/<run_id>

Paid (OpenAI), require --live:
    python scripts/run_evaluation.py prepare-corpus --live    # embed corpus once
    python scripts/run_evaluation.py run --live --deterministic-only
    python scripts/run_evaluation.py run --live --systems hybrid,agentic \
        --slice multi_hop --limit 10 --pricing eval_data/pricing.example.json

All runs use the isolated evaluation database (EVAL_DATABASE_URL, default
<DATABASE_URL database>_eval -> "ragdb_eval"), never the application DB.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.evaluation.datasets import (  # noqa: E402
    DatasetValidationError,
    load_dataset,
    resolve_evidence_chunks,
    verify_corpus,
)
from app.evaluation.schemas import SLICES, SYSTEMS  # noqa: E402

DEFAULT_DATASET = ROOT / "eval_data" / "golden_dataset.json"
DEFAULT_OUTPUT = ROOT / "eval_results"
DEFAULT_MAX_LLM_CALLS = 600


# Factories are module-level so tests can replace them with fakes.

def get_settings():
    from app.core.config import get_settings as settings

    return settings()


def open_eval_db(settings):
    from app.evaluation.corpus import create_eval_engine, session_factory

    return session_factory(create_eval_engine(settings))


def build_adapters(systems: List[str]):
    from app.evaluation.adapters import build_adapters as build

    return build(systems)


def build_judges(model_name: str):
    from app.evaluation.judges import JudgeSuite

    return JudgeSuite(model_name)


def warm_up(systems: List[str]) -> None:
    """Load the local cross-encoder before timing (no paid calls)."""
    if {"hybrid", "agentic"} & set(systems):
        from app.retrieval.reranker import get_reranker

        get_reranker()


# ---------------------------------------------------------------------------

def _load_valid(path: Path):
    loaded = load_dataset(path)
    verify_corpus(loaded)
    resolve_evidence_chunks(loaded)
    return loaded


def cmd_validate(args) -> int:
    loaded = _load_valid(args.dataset)
    examples = loaded.dataset.examples
    counts = {}
    for example in examples:
        counts[example.slice] = counts.get(example.slice, 0) + 1
    print(json.dumps({
        "status": "valid",
        "dataset_version": loaded.dataset.dataset_version,
        "sha256": loaded.sha256,
        "examples": len(examples),
        "reviewed": sum(e.review_status == "reviewed" for e in examples),
        "answerable": sum(e.answerable for e in examples),
        "slices": counts,
        "documents": len(loaded.dataset.corpus.documents),
    }, indent=2))
    return 0


def cmd_prepare(args) -> int:
    loaded = _load_valid(args.dataset)
    if not args.live:
        print("prepare-corpus embeds the corpus with OpenAI (paid, small). "
              "Re-run with --live to proceed.")
        return 2
    factory = open_eval_db(get_settings())
    from app.evaluation.corpus import prepare_corpus

    with factory() as db:
        print(json.dumps(prepare_corpus(db, loaded), indent=2))
    return 0


def _systems(value: str) -> List[str]:
    systems = [s.strip() for s in value.split(",") if s.strip()]
    bad = [s for s in systems if s not in SYSTEMS]
    if bad or not systems:
        raise argparse.ArgumentTypeError(f"choose from {','.join(SYSTEMS)}")
    return systems


def cmd_run(args) -> int:
    from app.evaluation.runner import (
        BudgetExceeded,
        EvaluationRunner,
        RunOptions,
        build_plan,
        new_run_id,
    )

    loaded = _load_valid(args.dataset)
    settings = get_settings()
    judge_model = None if args.deterministic_only else (
        args.judge_model or settings.EVAL_JUDGE_MODEL or settings.LLM_MODEL)
    options = RunOptions(
        systems=args.systems, slices=args.slice, limit=args.limit,
        include_drafts=args.include_drafts,
        judges_enabled=not args.deterministic_only, judge_model=judge_model,
        max_llm_calls=args.max_llm_calls)
    plan = build_plan(loaded, options, settings.MAX_RETRIEVAL_RETRIES)
    print(json.dumps({"plan": plan.describe(),
                      "max_llm_calls": options.max_llm_calls,
                      "judge_model": judge_model}, indent=2))
    if not plan.units:
        print("Nothing selected.")
        return 1
    if plan.worst_case_llm_calls > options.max_llm_calls:
        print(f"Refusing: worst case exceeds --max-llm-calls "
              f"{options.max_llm_calls}.")
        return 3
    if not args.live:
        print("Dry run only. Executing makes paid OpenAI calls "
              "(embeddings, generation, agent steps"
              + ("" if args.deterministic_only else ", judges")
              + "). Re-run with --live to execute.")
        return 0

    pricing = None
    if args.pricing:
        from app.evaluation.reporting import load_pricing

        pricing = load_pricing(args.pricing)

    factory = open_eval_db(settings)
    from app.evaluation.corpus import document_id_map
    from app.evaluation.retrieval_eval import EvidenceIndex

    with factory() as db:
        index = EvidenceIndex(document_id_map(db, loaded))
    warm_up(options.systems)

    runner = EvaluationRunner(
        loaded=loaded, adapters=build_adapters(options.systems),
        session_factory=factory, evidence_index=index, options=options,
        settings=settings,
        judge_suite=build_judges(judge_model) if judge_model else None,
        progress=print)

    if args.resume:
        run_dir, resume = Path(args.resume), True
    else:
        run_dir, resume = args.output_dir / new_run_id(), False
    try:
        runner.run(run_dir, resume=resume, extra_metadata={
            "pricing_file": args.pricing.name if args.pricing else None,
            "warmup": {"cross_encoder_loaded_before_timing": True}})
    except BudgetExceeded as error:
        print(f"Refusing: {error}")
        return 3
    finally:
        if run_dir.joinpath("metadata.json").exists():
            from app.evaluation.reporting import write_reports

            write_reports(run_dir, pricing)
    print(f"Results: {run_dir}")
    return 0


def cmd_report(args) -> int:
    from app.evaluation.reporting import load_pricing, write_reports

    pricing = load_pricing(args.pricing) if args.pricing else None
    write_reports(Path(args.run_dir), pricing)
    print((Path(args.run_dir) / "report.md").read_text(encoding="utf-8"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def dataset_arg(p):
        p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)

    p = sub.add_parser("validate", help="validate dataset + corpus (free)")
    dataset_arg(p)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("prepare-corpus", help="index corpus into eval DB (paid)")
    dataset_arg(p)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("run", help="run the benchmark (dry run without --live)")
    dataset_arg(p)
    p.add_argument("--systems", type=_systems, default=list(SYSTEMS),
                   help="comma-separated: vector,hybrid,agentic")
    p.add_argument("--slice", action="append", choices=SLICES,
                   help="repeatable; default all slices")
    p.add_argument("--limit", type=int, help="first N selected questions")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--deterministic-only", action="store_true",
                   help="skip paid LLM judges")
    p.add_argument("--judge-model", help="default EVAL_JUDGE_MODEL or LLM_MODEL")
    p.add_argument("--pricing", type=Path, help="JSON price table for cost")
    p.add_argument("--max-llm-calls", type=int, default=DEFAULT_MAX_LLM_CALLS)
    p.add_argument("--include-drafts", action="store_true")
    p.add_argument("--resume", help="existing run directory to continue")
    p.add_argument("--live", action="store_true",
                   help="authorize paid OpenAI calls")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="rebuild summary/report from results")
    p.add_argument("run_dir")
    p.add_argument("--pricing", type=Path)
    p.set_defaults(func=cmd_report)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.WARNING)
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except DatasetValidationError as error:
        print("Dataset invalid:")
        for problem in error.errors:
            print(f"  - {problem}")
        return 4


if __name__ == "__main__":
    sys.exit(main())
