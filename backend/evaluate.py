import argparse
import csv
import json
import math
import re
import time
import random

from datetime import datetime
from pathlib import Path
from statistics import mean

import httpx

ROOT = Path(__file__).resolve().parent.parent

EXPERIMENTS = {
    "dense_unfiltered": {"mode": "dense", "version_aware": False},
    "hybrid_unfiltered": {"mode": "hybrid", "version_aware": False},
    "version_aware_hybrid": {"mode": "hybrid", "version_aware": True},
}


def score_case(case, result, error=None):
    chunks = result.get("retrieved_chunks", [])
    citations = result.get("citations", [])

    gold = set(case["gold_document_ids"])

    retrieved = {chunk["document_id"] for chunk in chunks}

    cited = {citation["document_id"] for citation in citations}

    valid_versions = set(case["versions"])

    recall = len(gold & retrieved) / len(gold) if gold else None

    reciprocal_rank = 0.0 if gold else None

    for rank, chunk in enumerate(chunks, start=1):
        if chunk["document_id"] in gold:
            reciprocal_rank = 1 / rank
            break

    citation_coverage = len(gold & cited) / len(gold) if gold else None

    wrong_version_chunks = sum(
        chunk["version"] not in valid_versions for chunk in chunks
    )

    answer = result.get("answer", "") or ""
    answered = result.get("answerable") is True

    if case["answerable"]:
        answer_match = (
            not error
            and answered
            and all(
                re.search(pattern, answer, re.IGNORECASE)
                for pattern in case["patterns"]
            )
        )
    else:
        answer_match = None

    abstention_correct = None

    if not case["answerable"]:
        abstention_correct = (
            not error
            and result.get("answerable") is False
            and result.get("status") == "insufficient_evidence"
        )

    return {
        "case_id": case["id"],
        "category": case["category"],
        "query": case["query"],
        "expected_patterns": case["patterns"],
        "gold_documents": case["gold_document_ids"],
        "recall": recall,
        "reciprocal_rank": reciprocal_rank,
        "citation_coverage": citation_coverage,
        "wrong_version_chunks": wrong_version_chunks,
        "retrieved_count": len(chunks),
        "answer_match": answer_match,
        "abstention_correct": abstention_correct,
        "total_ms": result.get("total_ms"),
        "retrieval_ms": result.get("retrieval_ms"),
        "tokens": result.get("token_usage", {}).get("total_tokens"),
        "answer": answer,
        "citations": citations,
        "retrieved_chunks": chunks,
        "error": error,
    }


def average(rows, key):
    values = [row[key] for row in rows if row[key] is not None]

    return round(mean(values), 4) if values else None


def percentile(values, p):
    if not values:
        return None

    values = sorted(values)
    index = math.ceil(p * len(values)) - 1

    return round(values[index], 2)


def summarize(rows):
    retrieved = sum(row["retrieved_count"] for row in rows)

    wrong = sum(row["wrong_version_chunks"] for row in rows)

    latencies = [row["total_ms"] for row in rows if row["total_ms"] is not None]

    return {
        "questions": len(rows),
        "request_errors": sum(row["error"] is not None for row in rows),
        "recall_at_k": average(rows, "recall"),
        "mrr": average(rows, "reciprocal_rank"),
        "answer_match_rate": average(rows, "answer_match"),
        "citation_coverage": average(rows, "citation_coverage"),
        "abstention_accuracy": average(rows, "abstention_correct"),
        "version_contamination": (round(wrong / retrieved, 4) if retrieved else None),
        "retrieved_chunks": retrieved,
        "wrong_version_chunks": wrong,
        "p95_latency_ms": percentile(latencies, 0.95),
        "average_latency_ms": average(rows, "total_ms"),
        "average_retrieval_ms": average(rows, "retrieval_ms"),
        "average_tokens": average(rows, "tokens"),
    }


def select_benchmark(cases):
    rng = random.Random(42)

    selected = []

    for version in ["v1.0", "v2.0", "v3.0"]:

        candidates = [
            case
            for case in cases
            if case["category"] == "explicit_version" and case["versions"] == [version]
        ]

        selected.extend(rng.sample(candidates, 3))

    for category in ["latest_version", "version_comparison", "unanswerable"]:

        candidates = [case for case in cases if case["category"] == category]

        selected.extend(rng.sample(candidates, 4))

    rng.shuffle(selected)

    return selected


def evaluate(base_url, limit, delay, top_k):

    cases = json.loads((ROOT / "data" / "eval_cases.json").read_text(encoding="utf-8"))

    cases = select_benchmark(cases)

    if limit is not None:
        cases = cases[:limit]

    print(f"Evaluation questions: {len(cases)}")
    print(f"Total API requests: {len(cases) * len(EXPERIMENTS)}")

    results = {name: [] for name in EXPERIMENTS}

    with httpx.Client(timeout=120.0) as client:

        for index, case in enumerate(cases):

            # Rotate experiment order to reduce warm-up bias.
            names = list(EXPERIMENTS)
            offset = index % len(names)
            names = names[offset:] + names[:offset]

            for name in names:
                parameters = EXPERIMENTS[name]

                payload = {
                    "query": case["query"],
                    "product": "payment-api",
                    "top_k": top_k,
                    **parameters,
                }

                print(f"[{index + 1}/{len(cases)}] " f"{name} | {case['id']}")

                result = {}
                error = None

                try:
                    response = client.post(f"{base_url}/api/ask", json=payload)

                    if not response.is_success:
                        print(f"Status code: {response.status_code}")
                        print(f"Response body: {response.text}")

                    response.raise_for_status()
                    result = response.json()

                except Exception as exc:
                    error = str(exc)
                    print(f"Request failed: {error}")

                row = score_case(case, result, error)
                results[name].append(row)

                time.sleep(delay)

    summaries = {name: summarize(rows) for name, rows in results.items()}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_dir = ROOT / "eval_results" / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {"top_k": top_k, "summary": summaries, "results": results}

    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    with (output_dir / "manual_review.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "case_id",
                "experiment",
                "query",
                "expected_patterns",
                "answer",
                "citations",
                "correct",
            ]
        )

        for name, rows in results.items():
            for row in rows:
                writer.writerow(
                    [
                        row["case_id"],
                        name,
                        row["query"],
                        json.dumps(row["expected_patterns"]),
                        row["answer"],
                        json.dumps(row["citations"]),
                        "",
                    ]
                )

    print(json.dumps(summaries, indent=2))
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--base-url", default="http://localhost:8000")

    parser.add_argument("--limit", type=int)
    parser.add_argument("--delay", type=float, default=2)
    parser.add_argument("--top-k", type=int, default=4)

    args = parser.parse_args()

    evaluate(args.base_url.rstrip("/"), args.limit, args.delay, args.top_k)
