#!/usr/bin/env python3
"""LongMemEval benchmark runner for mem0 OSS with DeepSeek LLM.

This script evaluates mem0's long-term memory capabilities on the LongMemEval-S
(or -M) dataset using the self-hosted OSS Memory class.  It records:

* Per-stage latency (add, search, answer generation)
* LLM token consumption (via DeepSeek response_callback)
* Data-flow snapshots (input sizes, extracted memories, retrieved results)
* Retrieval recall (whether ground-truth sessions appear in top-K results)
* End-to-end QA accuracy (exact / substring match against ground truth)

Example
-------
# 1. Download dataset from HuggingFace
pip install huggingface_hub
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='xiaowu0162/longmemeval-cleaned',
    filename='longmemeval_s_cleaned.json',
    repo_type='dataset',
    local_dir='./evaluation/data'
)
"

# 2. Run evaluation (quick smoke test on 10 questions)
export DEEPSEEK_API_KEY=sk-...
python evaluation/run_longmemeval.py \
    --dataset evaluation/data/longmemeval_s_cleaned.json \
    --output evaluation/results/longmemeval_mem0.json \
    --limit 10 \
    --top_k 10

# 3. Run full evaluation
python evaluation/run_longmemeval.py \
    --dataset evaluation/data/longmemeval_s_cleaned.json \
    --output evaluation/results/longmemeval_mem0.json \
    --top_k 10
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# Allow importing mem0 from repo root
REPO_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(REPO_ROOT))

from mem0 import Memory  # noqa: E402
from evaluation.utils.mem0_profiler import Mem0Profiler  # noqa: E402


def load_dataset(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"Loaded {len(data)} questions from {path}")
    return data


def build_mem0_config(args: argparse.Namespace) -> dict:
    """Construct a MemoryConfig dict for the benchmark run."""
    return {
        "vector_store": {
            "provider": "faiss",
            "config": {
                "collection_name": args.faiss_collection,
                "path": args.faiss_path,
                "embedding_model_dims": args.embedding_dims,
                "distance_strategy": "cosine",
            },
        },
        "llm": {
            "provider": "deepseek",
            "config": {
                "model": args.deepseek_model,
                "api_key": os.getenv("DEEPSEEK_API_KEY"),
                "temperature": 0.1,
                "max_tokens": 2000,
                "deepseek_base_url": os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com"),
            },
        },
        "embedder": {
            "provider": args.embedder_provider,
            "config": {
                "model": args.embedder_model,
                "api_key": os.getenv("OPENAI_API_KEY") if args.embedder_provider == "openai" else None,
            },
        },
        "history_db_path": args.history_db_path,
        "version": "v1.1",
    }


def evaluate_question(
    item: dict,
    memory: Memory,
    profiler: Mem0Profiler,
    deepseek_client: Any,
    deepseek_model: str,
    top_k: int,
) -> dict:
    """Ingest a single question's haystack, search, answer, and score."""
    qid = item["question_id"]
    question = item["question"]
    answer_gt = item.get("answer", "")
    question_type = item.get("question_type", "unknown")
    answer_session_ids = set(item.get("answer_session_ids", []))
    sessions = item.get("haystack_sessions", [])
    session_ids = item.get("haystack_session_ids", [])

    profiler.start_run(qid, question)

    # ------------------------------------------------------------------
    # Stage 1: ingest every session into mem0
    # ------------------------------------------------------------------
    for idx, session in enumerate(sessions):
        sid = session_ids[idx] if idx < len(session_ids) else f"session_{idx}"
        # session is a list of {"role": "...", "content": "..."}
        profiler.add_memory(
            messages=session,
            user_id=qid,
            metadata={"session_id": sid, "session_index": idx, "question_type": question_type},
            infer=True,
        )

    # ------------------------------------------------------------------
    # Stage 2: search with the question
    # ------------------------------------------------------------------
    search_result = profiler.search_memory(
        query=question,
        filters={"user_id": qid},
        top_k=top_k,
        threshold=0.0,
    )
    memories = search_result.get("results", [])

    # ------------------------------------------------------------------
    # Stage 3: generate answer
    # ------------------------------------------------------------------
    generated = profiler.generate_answer(
        question=question,
        memories=memories,
        client=deepseek_client,
        model=deepseek_model,
        temperature=0.0,
        max_context_memories=top_k,
    )

    # ------------------------------------------------------------------
    # Stage 4: retrieval recall
    # ------------------------------------------------------------------
    retrieved_sids = set()
    for m in memories:
        payload = m.get("metadata") or m.get("payload") or {}
        if isinstance(payload, dict):
            retrieved_sids.add(payload.get("session_id", ""))

    # Remove empty strings
    retrieved_sids.discard("")
    recall_hit = bool(answer_session_ids & retrieved_sids) if answer_session_ids else None

    # ------------------------------------------------------------------
    # Stage 5: answer matching
    # ------------------------------------------------------------------
    gt_norm = answer_gt.strip().lower()
    pred_norm = generated.strip().lower()
    exact_match = pred_norm == gt_norm
    contains_answer = gt_norm in pred_norm

    profiler.current_run["evaluation"] = {
        "question_type": question_type,
        "ground_truth": answer_gt,
        "generated_answer": generated,
        "answer_session_ids": list(answer_session_ids),
        "retrieval_recall": recall_hit,
        "exact_match": exact_match,
        "contains_answer": contains_answer,
        "retrieved_count": len(memories),
        "retrieved_session_ids": list(retrieved_sids)[:20],
    }
    profiler.end_run()
    return profiler.runs[-1]


def print_summary(runs: list):
    """Print aggregate statistics to stdout."""
    total = len(runs)
    if total == 0:
        print("No completed runs to summarize.")
        return

    # Filter runs that have evaluation data
    eval_runs = [r for r in runs if "evaluation" in r]

    recall_hits = [r["evaluation"]["retrieval_recall"] for r in eval_runs if r["evaluation"].get("retrieval_recall") is not None]
    exact_matches = [r["evaluation"]["exact_match"] for r in eval_runs]
    contains = [r["evaluation"]["contains_answer"] for r in eval_runs]

    avg_total_latency_ms = sum(r.get("total_latency_ms", 0) for r in runs) / total
    avg_add_latency_ms = sum(
        s["latency_ms"] for r in runs for s in r.get("stages", []) if s["name"] == "memory.add"
    ) / total
    avg_search_latency_ms = sum(
        s["latency_ms"] for r in runs for s in r.get("stages", []) if s["name"] == "memory.search"
    ) / total
    avg_answer_latency_ms = sum(
        s["latency_ms"] for r in runs for s in r.get("stages", []) if s["name"] == "llm.answer"
    ) / total

    total_tokens_prompt = sum(r.get("total_tokens", {}).get("prompt", 0) for r in runs)
    total_tokens_completion = sum(r.get("total_tokens", {}).get("completion", 0) for r in runs)
    total_tokens_total = sum(r.get("total_tokens", {}).get("total", 0) for r in runs)

    print("\n" + "=" * 60)
    print("LongMemEval Evaluation Summary")
    print("=" * 60)
    print(f"Total questions evaluated : {total}")
    print(f"Retrieval recall@K        : {sum(recall_hits) / len(recall_hits) * 100:.1f}%  ({sum(recall_hits)}/{len(recall_hits)})")
    print(f"Exact match accuracy      : {sum(exact_matches) / len(exact_matches) * 100:.1f}%  ({sum(exact_matches)}/{len(exact_matches)})")
    print(f"Contains answer accuracy  : {sum(contains) / len(contains) * 100:.1f}%  ({sum(contains)}/{len(contains)})")
    print("-" * 60)
    print(f"Avg total latency         : {avg_total_latency_ms / 1000:.1f}s")
    print(f"Avg memory.add latency    : {avg_add_latency_ms / 1000:.1f}s")
    print(f"Avg memory.search latency : {avg_search_latency_ms:.0f}ms")
    print(f"Avg LLM answer latency    : {avg_answer_latency_ms:.0f}ms")
    print("-" * 60)
    print(f"Total prompt tokens       : {total_tokens_prompt:,}")
    print(f"Total completion tokens   : {total_tokens_completion:,}")
    print(f"Total tokens              : {total_tokens_total:,}")
    print("=" * 60)

    # Per-category breakdown
    from collections import defaultdict
    cat_stats = defaultdict(lambda: {"total": 0, "recall": 0, "exact": 0, "contain": 0})
    for r in eval_runs:
        ev = r["evaluation"]
        cat = ev["question_type"]
        cat_stats[cat]["total"] += 1
        if ev.get("retrieval_recall"):
            cat_stats[cat]["recall"] += 1
        if ev["exact_match"]:
            cat_stats[cat]["exact"] += 1
        if ev["contains_answer"]:
            cat_stats[cat]["contain"] += 1

    if cat_stats:
        print("\nPer-category breakdown")
        print(f"{'Category':<30} {'Count':>6} {'Recall':>8} {'Exact':>8} {'Contain':>8}")
        print("-" * 62)
        for cat, st in sorted(cat_stats.items()):
            print(
                f"{cat:<30} {st['total']:>6} "
                f"{st['recall'] / st['total'] * 100:>7.1f}% "
                f"{st['exact'] / st['total'] * 100:>7.1f}% "
                f"{st['contain'] / st['total'] * 100:>7.1f}%"
            )
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Run LongMemEval benchmark on mem0 OSS")
    parser.add_argument("--dataset", required=True, help="Path to longmemeval_s_cleaned.json")
    parser.add_argument("--output", default="evaluation/results/longmemeval_mem0.json", help="Output JSON path")
    parser.add_argument("--top_k", type=int, default=10, help="Number of memories to retrieve")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions (for smoke testing)")
    parser.add_argument("--deepseek_model", default="deepseek-chat", help="DeepSeek chat model name")
    parser.add_argument("--embedder_provider", default="huggingface", choices=["openai", "huggingface"], help="Embedding provider")
    parser.add_argument("--embedder_model", default="all-MiniLM-L6-v2", help="Embedding model name")
    parser.add_argument("--embedding_dims", type=int, default=384, help="Embedding dimensions")
    parser.add_argument("--faiss_collection", default="longmemeval", help="FAISS collection name")
    parser.add_argument("--faiss_path", default="/tmp/mem0_longmemeval_faiss", help="FAISS persist path")
    parser.add_argument("--history_db_path", default="/tmp/mem0_longmemeval_history.db", help="SQLite history DB path")
    args = parser.parse_args()

    if not os.getenv("DEEPSEEK_API_KEY"):
        print("ERROR: DEEPSEEK_API_KEY environment variable is required.")
        sys.exit(1)

    if args.embedder_provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is required when using OpenAI embedder.")
        sys.exit(1)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    dataset = load_dataset(args.dataset)
    if args.limit:
        dataset = dataset[: args.limit]

    # DeepSeek client for answer generation (re-uses same base URL / key)
    from openai import OpenAI
    deepseek_client = OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com"),
    )

    config = build_mem0_config(args)
    memory = Memory(config=config)
    profiler = Mem0Profiler(memory)

    results: list = []
    for item in tqdm(dataset, desc="Evaluating LongMemEval"):
        try:
            run_result = evaluate_question(
                item, memory, profiler, deepseek_client, args.deepseek_model, args.top_k
            )
            results.append(run_result)

            # Incremental save after every question
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            # Clean up memories for this question to keep runs isolated
            try:
                memory.delete_all(user_id=item["question_id"])
            except Exception as e:
                # Some vector stores may not implement delete_all cleanly
                print(f"Warning: delete_all failed for {item['question_id']}: {e}")

        except Exception as e:
            print(f"ERROR on question {item.get('question_id', '?')}: {e}")
            import traceback

            traceback.print_exc()
            continue

    print_summary(results)
    print(f"\nDetailed results saved to: {args.output}")


if __name__ == "__main__":
    main()
