"""Command-line entry point for the LLM Evaluation Pipeline.

Examples
--------
Quick demo (5 questions from qa_general on every available model)::

    python main.py --demo

Custom run::

    python main.py --dataset qa_technical --num 10 --models llama-3.1-8b,gemini-flash

Disable RAGAS (faster) or enable the consistency test::

    python main.py --demo --no-ragas
    python main.py --dataset qa_reasoning --num 5 --consistency
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from src import config
from src.schemas import EvaluationResult
from src.utils import list_sample_datasets, load_sample_dataset, load_questions_from_file

logger = config.get_logger("main")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate and compare LLMs with RAGAS + custom metrics."
    )
    parser.add_argument(
        "--dataset",
        default="qa_general",
        help="Sample dataset name (qa_general/qa_technical/qa_reasoning) "
        "or a path to a custom QA JSON file.",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Comma-separated model names. Default: all models with an API key.",
    )
    parser.add_argument("--num", type=int, default=5, help="Number of questions.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Demo mode: 5 questions from qa_general (overrides --dataset/--num).",
    )
    parser.add_argument(
        "--consistency",
        action="store_true",
        help="Run each model 3x per question to measure stability.",
    )
    parser.add_argument(
        "--no-ragas",
        action="store_true",
        help="Skip RAGAS metrics (faster, fewer API calls).",
    )
    parser.add_argument(
        "--list-datasets", action="store_true", help="List bundled datasets and exit."
    )
    return parser.parse_args(argv)


def load_questions(dataset: str):
    """Load by sample name if known, else treat the value as a file path."""
    samples = list_sample_datasets()
    if dataset in samples:
        return load_sample_dataset(dataset), dataset
    return load_questions_from_file(dataset), dataset


def print_summary(result: EvaluationResult) -> None:
    """Pretty-print the model leaderboard to stdout."""
    summaries = sorted(
        result.model_summaries, key=lambda s: (s.overall_rank or 9999)
    )

    def f(value, nd=3):
        return f"{value:.{nd}f}" if isinstance(value, (int, float)) else "  -  "

    header = (
        f"{'#':<3}{'model':<16}{'overall':>9}{'faith':>8}{'relev':>8}"
        f"{'instr':>8}{'latency':>9}{'errors':>8}"
    )
    print("\n" + "=" * len(header))
    print(f"RESULTS — run #{result.run.id}  ({result.run.dataset_name})")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{(s.overall_rank or 0):<3}{s.model_name:<16}"
            f"{f(s.avg_overall_score):>9}{f(s.avg_faithfulness):>8}"
            f"{f(s.avg_relevancy):>8}{f(s.avg_instruction_following):>8}"
            f"{f(s.avg_latency, 2):>9}{s.num_errors:>8}"
        )
    print("=" * len(header) + "\n")


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    config.setup_logging()

    if args.list_datasets:
        for name, path in list_sample_datasets().items():
            print(f"  {name:<16} {path}")
        return 0

    dataset = "qa_general" if args.demo else args.dataset
    num = 5 if args.demo else args.num

    if not (config.GROQ_API_KEY or config.GOOGLE_API_KEY):
        logger.error(
            "No API keys found. Copy .env.example to .env and add GROQ_API_KEY "
            "and/or GOOGLE_API_KEY."
        )
        return 1

    try:
        questions, dataset_name = load_questions(dataset)
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not load dataset %r: %s", dataset, exc)
        return 1

    model_names = [m.strip() for m in args.models.split(",") if m.strip()] or None

    # Imported here so --list-datasets works without the heavy LLM stack.
    from src.pipeline import EvaluationPipeline

    pipeline = EvaluationPipeline(
        model_names=model_names,
        use_consistency=args.consistency,
        use_ragas=not args.no_ragas,
    )
    if not pipeline.runner.active_model_names:
        logger.error("No usable models (check API keys / --models). Aborting.")
        return 1

    result = pipeline.run_sync(questions[:num], dataset_name)
    print_summary(result)
    print(f"Saved to {config.DB_PATH}. Launch the dashboard with:")
    print("    streamlit run src/ui/app.py\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
