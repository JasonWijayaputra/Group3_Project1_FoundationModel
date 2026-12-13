"""Model & prompt experiments for the AI/ML QA gold dataset.

Backend: a local Ollama daemon (no API key, no per-call cost). The script reads
``evaluation/gold.json``, runs a matrix of prompt strategies x sampling
parameters, and writes results under ``results/``.

Usage (see later phases for sweep/full):
    python models/model.py --phase smoke --model qwen2.5:3b
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import ollama

ROOT = Path(__file__).resolve().parent.parent
GOLD_PATH = ROOT / "evaluation" / "gold.json"
RESULTS_DIR = ROOT / "results"

DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_SEED = 42
DEFAULT_TIMEOUT = 120

# Answer-extraction marker used by the chain-of-thought variant.
ANSWER_MARKER = re.compile(r"answer\s*:", re.IGNORECASE)

SYSTEM_BASE = (
    "You are a precise AI/ML tutor. Answer in exactly one concise sentence, "
    "in the same language as the question (English or Indonesian). "
    "Return only the final answer: no preamble, no bullet points, no "
    "step-by-step reasoning, no restatement of the question."
)
SYSTEM_COT = SYSTEM_BASE + (
    " If you reason, keep it internal; end your reply with one line in the "
    "exact form 'Answer: <one concise sentence>'."
)

# Deliberately outside gold.json so the few-shot examples cannot leak a gold answer.
FEW_SHOT_PREFIX = (
    "Q: What is photosynthesis?\n"
    "A: Photosynthesis is the process by which plants convert light into chemical energy.\n\n"
    "Q: Apa itu gravitasi?\n"
    "A: Gravitasi adalah gaya tarik-menarik antara dua benda yang bermassa.\n\n"
)

PROMPT_TYPES = ("zero_shot_concise", "few_shot", "cot_final")
TEMPERATURES = (0.0, 0.5, 1.0)
TOP_KS = (20, 40)

# 4 normal + one representative of every edge_* category, including QA037
# (empty query) to exercise the API-rejection fallback.
SUBSET_IDS = (
    "QA001", "QA008", "QA021", "QA024",
    "QA027", "QA028", "QA030", "QA032", "QA033", "QA034", "QA036",
    "QA037", "QA038", "QA039", "QA040",
)

FAIL_THRESHOLD = 0.5


def load_gold(path: Path = GOLD_PATH) -> list[dict[str, Any]]:
    """Load gold samples. Query strings are used verbatim for matching."""
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def build_messages(prompt_type: str, query: str) -> list[dict[str, str]]:
    """Build chat messages for one of the supported prompt strategies."""
    if prompt_type not in PROMPT_TYPES:
        raise ValueError(f"unknown prompt_type: {prompt_type}")

    system = SYSTEM_COT if prompt_type == "cot_final" else SYSTEM_BASE

    if prompt_type == "few_shot":
        user = FEW_SHOT_PREFIX + f"Q: {query}\nA:"
    else:
        user = query

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def extract_final_answer(raw: str, prompt_type: str) -> tuple[str, str | None]:
    """Return (final_answer, note).

    ``cot_final`` keeps only text after the last ``Answer:`` marker. Other
    variants return the stripped raw reply. A missing marker is reported as a
    note so it can be logged as an error without dropping the sample.
    """
    text = raw.strip()
    if prompt_type != "cot_final":
        return text, None

    matches = list(ANSWER_MARKER.finditer(text))
    if not matches:
        return text, "answer_marker_missing"

    tail = text[matches[-1].end():].strip()
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    if not lines:
        return text, "answer_marker_empty"
    return lines[0], None


def similarity(reference: str, candidate: str) -> float:
    """Local scoring helper mirroring the evaluator contract in the docs."""
    return difflib.SequenceMatcher(
        None, reference.lower(), candidate.lower()
    ).ratio()


def make_client(timeout: float = DEFAULT_TIMEOUT, host: str = DEFAULT_HOST) -> ollama.Client:
    return ollama.Client(host=host, timeout=timeout)


def call_model(
    client: ollama.Client,
    *,
    model: str,
    prompt_type: str,
    query: str,
    temperature: float,
    top_k: int,
    seed: int,
    num_predict: int = 96,
) -> dict[str, Any]:
    """One generation, with latency measurement and error capture.

    Empty queries are attempted as-is first; if the daemon rejects them, a
    single-space placeholder is retried and the fallback is recorded.
    """
    messages = build_messages(prompt_type, query)
    options: dict[str, Any] = {
        "temperature": temperature,
        "top_k": top_k,
        "seed": seed,
        "num_predict": num_predict,
    }

    started = time.perf_counter()
    error: str | None = None
    fallback: str | None = None
    raw = ""
    eval_count: int | None = None

    try:
        response = client.chat(model=model, messages=messages, options=options)
        raw = response["message"]["content"]
        eval_count = response.get("eval_count")
    except Exception as exc:  # noqa: BLE001 - every failure must be recorded
        first_error = f"{type(exc).__name__}: {exc}"
        if query.strip() == "":
            messages[-1]["content"] = " "
            fallback = "empty_query_placeholder"
            try:
                response = client.chat(model=model, messages=messages, options=options)
                raw = response["message"]["content"]
                eval_count = response.get("eval_count")
                error = None
            except Exception as retry_exc:  # noqa: BLE001
                error = f"{first_error} | retry: {retry_exc}"
        else:
            error = first_error

    latency = round(time.perf_counter() - started, 3)
    answer, extraction_note = extract_final_answer(raw, prompt_type)
    notes = [note for note in (fallback, extraction_note) if note]

    return {
        "response": answer,
        "raw_response": raw,
        "latency": latency,
        "status": "error" if error else "ok",
        "error": error,
        "notes": notes,
        "eval_count": eval_count,
        "model": model,
        "prompt_type": prompt_type,
        "temperature": temperature,
        "top_k": top_k,
        "seed": seed,
    }


def config_name(config: dict[str, Any]) -> str:
    return (
        f"{config['prompt_type']}_t{config['temperature']:.1f}"
        f"_k{config['top_k']}"
    )


def iter_configs() -> list[dict[str, Any]]:
    """3 prompt strategies x 3 temperatures x 2 top-k values = 18 configs."""
    return [
        {
            "prompt_type": prompt_type,
            "temperature": temperature,
            "top_k": top_k,
            "name": config_name(
                {
                    "prompt_type": prompt_type,
                    "temperature": temperature,
                    "top_k": top_k,
                }
            ),
        }
        for prompt_type in PROMPT_TYPES
        for temperature in TEMPERATURES
        for top_k in TOP_KS
    ]


def select_subset(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {sample["id"]: sample for sample in samples}
    missing = [sample_id for sample_id in SUBSET_IDS if sample_id not in by_id]
    if missing:
        raise ValueError(f"subset ids missing from gold.json: {missing}")
    return [by_id[sample_id] for sample_id in SUBSET_IDS]


def run_config(
    client: ollama.Client,
    samples: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    model: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Run one configuration over every sample and score it locally."""
    records: list[dict[str, Any]] = []
    for sample in samples:
        result = call_model(
            client,
            model=model,
            prompt_type=config["prompt_type"],
            query=sample["query"],
            temperature=config["temperature"],
            top_k=config["top_k"],
            seed=seed,
        )
        score = similarity(sample["answer"], result["response"])
        records.append(
            {
                "id": sample["id"],
                "query": sample["query"],
                "category": sample["category"],
                "criteria": sample["criteria"],
                "reference": sample["answer"],
                "config": config["name"],
                "prompt_type": config["prompt_type"],
                "temperature": config["temperature"],
                "top_k": config["top_k"],
                "model": model,
                "seed": seed,
                "response": result["response"],
                "raw_response": result["raw_response"],
                "score": round(score, 4),
                "latency": result["latency"],
                "status": result["status"],
                "error": result["error"],
                "notes": result["notes"],
            }
        )
    return records


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarise one config; rank by normal cases, not edge cases.

    SequenceMatcher scores for edge_* are systematically low even when the
    behaviour is correct (refusal/clarification), so they must not decide the
    winning configuration. See DATASET_DOCUMENTATION.md sections 3 and 6.
    """
    normal = [r for r in records if not r["category"].startswith("edge_")]
    all_scores = [r["score"] for r in records]
    normal_scores = [r["score"] for r in normal]
    return {
        "config": records[0]["config"],
        "prompt_type": records[0]["prompt_type"],
        "temperature": records[0]["temperature"],
        "top_k": records[0]["top_k"],
        "n": len(records),
        "avg_score": round(sum(all_scores) / len(all_scores), 4),
        "avg_score_normal": round(sum(normal_scores) / len(normal_scores), 4),
        "failures": sum(1 for score in all_scores if score < FAIL_THRESHOLD),
        "errors": sum(1 for r in records if r["status"] == "error"),
        "avg_latency": round(sum(r["latency"] for r in records) / len(records), 3),
    }


def rank_configs(sweep_stats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Best = highest average on normal cases, tie-broken by lower latency."""
    return sorted(
        sweep_stats,
        key=lambda stat: (-stat["avg_score_normal"], stat["avg_latency"]),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["smoke", "sweep", "full"], default="smoke")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    samples = load_gold()
    client = make_client(timeout=args.timeout, host=args.host)

    if args.phase == "smoke":
        sample = samples[0]
        result = call_model(
            client,
            model=args.model,
            prompt_type="zero_shot_concise",
            query=sample["query"],
            temperature=0.0,
            top_k=20,
            seed=args.seed,
        )
        print(json.dumps({"query": sample["query"], **result}, ensure_ascii=False))
        return

    raise NotImplementedError(f"phase '{args.phase}' is added in the next commit")


if __name__ == "__main__":
    main()
