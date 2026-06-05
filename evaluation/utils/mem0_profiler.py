"""Profiling utility for mem0 OSS memory operations.

Tracks per-question latency, LLM token usage (via response_callback), and
data-flow snapshots through add/search/answer stages.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class StageMetrics:
    name: str
    start_time: float = 0.0
    end_time: float = 0.0
    tokens_prompt: int = 0
    tokens_completion: int = 0
    tokens_total: int = 0
    data_before: Dict = field(default_factory=dict)
    data_after: Dict = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        return (self.end_time - self.start_time) * 1000


class Mem0Profiler:
    """Wraps a mem0 Memory instance to collect fine-grained metrics."""

    def __init__(self, memory_instance: Any):
        self.memory = memory_instance
        self.runs: List[Dict] = []
        self.current_run: Optional[Dict] = None
        self._install_llm_callback()

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _install_llm_callback(self) -> None:
        """Attach a token-capturing callback to the DeepSeek / OpenAI LLM config."""
        llm = getattr(self.memory, "llm", None)
        if llm is None or not hasattr(llm, "config"):
            return

        cfg = llm.config
        if hasattr(cfg, "response_callback"):

            def callback(llm_instance: Any, response: Any, params: Dict) -> None:
                usage = getattr(response, "usage", None)
                if usage is not None and self.current_run is not None:
                    self._accumulate_tokens(
                        prompt=getattr(usage, "prompt_tokens", 0),
                        completion=getattr(usage, "completion_tokens", 0),
                        total=getattr(usage, "total_tokens", 0),
                    )

            cfg.response_callback = callback

    def _accumulate_tokens(self, prompt: int, completion: int, total: int) -> None:
        if self.current_run is None:
            return
        tok = self.current_run.setdefault("total_tokens", {})
        tok["prompt"] = tok.get("prompt", 0) + prompt
        tok["completion"] = tok.get("completion", 0) + completion
        tok["total"] = tok.get("total", 0) + total

    def _summarize_messages(self, messages: List[Dict]) -> Dict:
        contents = [m.get("content", "") for m in messages if isinstance(m, dict)]
        return {
            "message_count": len(contents),
            "total_chars": sum(len(c) for c in contents),
            "sample": (contents[0][:300] + "...") if contents else "",
        }

    def _summarize_results(self, result: Any) -> Dict:
        """Create a compact, serializable summary of a memory result."""
        summary: Dict[str, Any] = {}

        if isinstance(result, dict):
            if "results" in result:
                results = result["results"]
                summary["result_count"] = len(results)
                if results and isinstance(results[0], dict):
                    summary["memories"] = [
                        str(r.get("memory", r.get("data", "")))[:250] for r in results[:5]
                    ]
                    if "score" in results[0]:
                        summary["scores"] = [round(float(r.get("score", 0)), 3) for r in results[:5]]
                    if "event" in results[0]:
                        summary["events"] = [r.get("event", "ADD") for r in results[:5]]
            else:
                # Could be a plain list returned from internal methods
                summary["result_count"] = len(result)
        elif isinstance(result, list):
            summary["result_count"] = len(result)
            if result and isinstance(result[0], dict):
                summary["memories"] = [
                    str(r.get("memory", r.get("data", "")))[:250] for r in result[:5]
                ]
                if "event" in result[0]:
                    summary["events"] = [r.get("event", "ADD") for r in result[:5]]
        else:
            summary["raw_type"] = type(result).__name__

        return summary

    # ------------------------------------------------------------------ #
    # Run lifecycle
    # ------------------------------------------------------------------ #
    def start_run(self, question_id: str, question: str) -> None:
        self.current_run = {
            "question_id": question_id,
            "question": question,
            "stages": [],
            "total_tokens": {"prompt": 0, "completion": 0, "total": 0},
            "start_time": time.time(),
        }

    def end_run(self) -> None:
        if self.current_run is None:
            return
        self.current_run["end_time"] = time.time()
        self.current_run["total_latency_ms"] = (
            self.current_run["end_time"] - self.current_run["start_time"]
        ) * 1000
        self.runs.append(self.current_run)
        self.current_run = None

    def _append_stage(self, stage: StageMetrics) -> None:
        if self.current_run is None:
            return
        self.current_run["stages"].append(
            {
                "name": stage.name,
                "latency_ms": round(stage.latency_ms, 2),
                "tokens": {
                    "prompt": stage.tokens_prompt,
                    "completion": stage.tokens_completion,
                    "total": stage.tokens_total,
                },
                "data_before": stage.data_before,
                "data_after": stage.data_after,
            }
        )

    # ------------------------------------------------------------------ #
    # Wrapped operations
    # ------------------------------------------------------------------ #
    def add_memory(self, messages: List[Dict], **kwargs) -> Any:
        """Wraps memory.add and records latency + data-flow snapshot."""
        t0 = time.time()
        result = self.memory.add(messages=messages, **kwargs)
        t1 = time.time()

        stage = StageMetrics(name="memory.add", start_time=t0, end_time=t1)
        stage.data_before = self._summarize_messages(messages)
        stage.data_after = self._summarize_results(result)

        # If a token callback fired during this add, attribute it to this stage
        if self.current_run is not None:
            tok = self.current_run.get("total_tokens", {})
            # Differential: tokens accumulated since last stage attribution
            stage.tokens_prompt = tok.get("prompt", 0)
            stage.tokens_completion = tok.get("completion", 0)
            stage.tokens_total = tok.get("total", 0)

        self._append_stage(stage)
        return result

    def search_memory(self, query: str, **kwargs) -> Any:
        """Wraps memory.search and records latency + data-flow snapshot."""
        t0 = time.time()
        result = self.memory.search(query, **kwargs)
        t1 = time.time()

        stage = StageMetrics(name="memory.search", start_time=t0, end_time=t1)
        stage.data_before = {"query": query[:500]}
        stage.data_after = self._summarize_results(result)

        self._append_stage(stage)
        return result

    def generate_answer(
        self,
        question: str,
        memories: List[Dict],
        client: Any,
        model: str,
        temperature: float = 0.0,
        max_context_memories: int = 10,
    ) -> str:
        """Generates an answer using retrieved memories and records metrics."""
        context_parts = []
        for idx, m in enumerate(memories[:max_context_memories]):
            text = m.get("memory") or m.get("data") or ""
            context_parts.append(f"[{idx + 1}] {text}")
        context = "\n".join(context_parts)

        prompt = (
            "You are a helpful assistant with access to a memory system.\n"
            "Use ONLY the provided memories to answer the question. "
            "If the answer is not contained in the memories, reply exactly with: I don't know.\n\n"
            f"Memories:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

        t0 = time.time()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        t1 = time.time()

        answer = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        tokens = {"prompt": 0, "completion": 0, "total": 0}
        if usage is not None:
            tokens["prompt"] = getattr(usage, "prompt_tokens", 0)
            tokens["completion"] = getattr(usage, "completion_tokens", 0)
            tokens["total"] = getattr(usage, "total_tokens", 0)
            self._accumulate_tokens(**tokens)

        stage = StageMetrics(
            name="llm.answer",
            start_time=t0,
            end_time=t1,
            tokens_prompt=tokens["prompt"],
            tokens_completion=tokens["completion"],
            tokens_total=tokens["total"],
        )
        stage.data_before = {
            "question": question[:500],
            "context_memory_count": len(memories),
            "context_chars": len(prompt),
        }
        stage.data_after = {"answer": answer[:500]}
        self._append_stage(stage)

        return answer

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.runs, f, indent=2, ensure_ascii=False)
