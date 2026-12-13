"""Run the complete evaluation over an existing model output file.

Usage:
    python evaluation/runner.py
    python evaluation/runner.py --model-output results/output.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

if __package__:
    from .evaluator import evaluate_outputs, summarize
else:
    from evaluator import evaluate_outputs, summarize

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GOLD_PATH = ROOT / "evaluation" / "gold.json"
DEFAULT_MODEL_OUTPUT = ROOT / "results" / "output.json"
DEFAULT_REPORT_PATH = ROOT / "results" / "report.json"
DEFAULT_SUMMARY_PATH = ROOT / "results" / "evaluation_summary.json"


def load_json_array(path: Path, label: str) -> list[dict[str, Any]]:
    """Load and validate a JSON array of objects."""
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list) or not all(
        isinstance(item, dict) for item in data
    ):
        raise ValueError(f"{label} must be a JSON array of objects: {path}")
    if not data:
        raise ValueError(f"{label} must not be empty: {path}")
    return data


def validate_gold(gold_samples: list[dict[str, Any]]) -> None:
    """Validate fields and identifiers needed by the evaluator."""
    required = {"id", "query", "answer", "category", "criteria"}
    ids: set[str] = set()
    for index, sample in enumerate(gold_samples):
        missing = required - sample.keys()
        if missing:
            raise ValueError(
                f"gold sample at index {index} is missing fields: {sorted(missing)}"
            )
        for field in required:
            if not isinstance(sample[field], str):
                raise ValueError(
                    f"gold sample {sample['id']!r} field {field!r} must be a string"
                )
        if sample["id"] in ids:
            raise ValueError(f"duplicate gold sample id: {sample['id']!r}")
        ids.add(sample["id"])


def validate_outputs(outputs: list[dict[str, Any]]) -> None:
    """Validate fields needed to evaluate every model output."""
    for index, output in enumerate(outputs):
        missing = {"query", "response"} - output.keys()
        if missing:
            raise ValueError(
                f"model output at index {index} is missing fields: {sorted(missing)}"
            )
        for field in ("query", "response"):
            if not isinstance(output[field], str):
                raise ValueError(
                    f"model output at index {index} field {field!r} must be a string"
                )
        if "status" in output and not isinstance(output["status"], str):
            raise ValueError(
                f"model output at index {index} field 'status' must be a string"
            )


def run_evaluation(
    gold_path: Path = DEFAULT_GOLD_PATH,
    model_output_path: Path = DEFAULT_MODEL_OUTPUT,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load inputs, evaluate every sample, and build the aggregate summary."""
    gold_samples = load_json_array(gold_path, "gold dataset")
    outputs = load_json_array(model_output_path, "model output")
    validate_gold(gold_samples)
    validate_outputs(outputs)
    results = evaluate_outputs(gold_samples, outputs)
    summary = summarize(results)
    summary["generated_at"] = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )
    summary["gold_dataset"] = str(gold_path)
    summary["model_output"] = str(model_output_path)
    return results, summary


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument(
        "--model-output",
        type=Path,
        default=DEFAULT_MODEL_OUTPUT,
        help="JSON array produced by models/model.py --phase full",
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_PATH)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        results, summary = run_evaluation(args.gold, args.model_output)
        write_json(args.report, results)
        write_json(args.summary, summary)
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
        parser.exit(1, f"evaluation failed: {exc}\n")

    print(f"Evaluated: {summary['total']} samples")
    print(f"Average score: {summary['average_score']:.4f}")
    print(
        f"Failures: {summary['failures']}/{summary['total']} "
        f"({summary['failure_rate']:.1%})"
    )
    print(
        "Behavior checks: "
        f"{summary['behavior_checks']['passed']} passed, "
        f"{summary['behavior_checks']['failed']} failed"
    )
    print(f"Report: {args.report}")
    print(f"Summary: {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
