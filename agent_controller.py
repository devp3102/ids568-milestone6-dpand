"""
Milestone 6 — Part 2: Multi-Tool Agent Controller
ReAct-style agent with LLM-based tool routing, retriever, and summarizer tools.
"""

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

from rag_pipeline import (
    DOCUMENTS,
    RAGPipeline,
    ollama_generate,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    DEFAULT_TOP_K,
)

# ─────────────────────────────────────────────────────────────────────────────
# Agent Configuration
# ─────────────────────────────────────────────────────────────────────────────
MAX_STEPS = 6
TRACES_DIR = "agent_traces"

# ─────────────────────────────────────────────────────────────────────────────
# Evaluation Tasks
# ─────────────────────────────────────────────────────────────────────────────
EVAL_TASKS = [
    {
        "task_id": "task_01",
        "query": "What is MLOps and why is it important for production ML systems?",
        "expected_tool": "retriever",
        "category": "factual_retrieval",
    },
    {
        "task_id": "task_02",
        "query": "How does a feature store prevent training-serving skew?",
        "expected_tool": "retriever",
        "category": "factual_retrieval",
    },
    {
        "task_id": "task_03",
        "query": "What are the deployment strategies for releasing new ML models safely?",
        "expected_tool": "retriever",
        "category": "factual_retrieval",
    },
    {
        "task_id": "task_04",
        "query": "How does RAG work and how does it reduce hallucination?",
        "expected_tool": "retriever",
        "category": "factual_retrieval",
    },
    {
        "task_id": "task_05",
        "query": "Which tools are used to detect data drift in production?",
        "expected_tool": "retriever",
        "category": "factual_retrieval",
    },
    {
        "task_id": "task_06",
        "query": "Summarize the key concepts in CI/CD for machine learning pipelines.",
        "expected_tool": "summarizer",
        "category": "retrieve_then_summarize",
    },
    {
        "task_id": "task_07",
        "query": "Give me a brief summary of how vector databases work for semantic search.",
        "expected_tool": "summarizer",
        "category": "retrieve_then_summarize",
    },
    {
        "task_id": "task_08",
        "query": "Summarize the main components of a model training pipeline.",
        "expected_tool": "summarizer",
        "category": "retrieve_then_summarize",
    },
    {
        "task_id": "task_09",
        "query": "What is the optimal hyperparameter configuration for fine-tuning GPT-5 on medical data?",
        "expected_tool": "retriever",
        "category": "out_of_scope",
    },
    {
        "task_id": "task_10",
        "query": "How do RAG and CI/CD practices together improve the reliability of ML systems?",
        "expected_tool": "retriever",
        "category": "multi_doc_reasoning",
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Trace Data Structures
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class ToolResult:
    tool_name: str
    input_text: str
    output: str
    success: bool
    duration_ms: float
    error: Optional[str] = None


@dataclass
class TraceStep:
    step_type: str   # "thought", "action", "observation", "answer"
    content: str
    elapsed_ms: float


@dataclass
class AgentTrace:
    trace_id: str
    task_id: str
    query: str
    steps: List[TraceStep] = field(default_factory=list)
    tool_calls: List[ToolResult] = field(default_factory=list)
    final_answer: str = ""
    success: bool = False
    total_ms: float = 0.0

    def add_step(self, step_type: str, content: str, elapsed_ms: float) -> None:
        self.steps.append(TraceStep(step_type=step_type, content=content, elapsed_ms=elapsed_ms))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "task_id": self.task_id,
            "query": self.query,
            "steps": [
                {
                    "step_type": s.step_type,
                    "content": s.content,
                    "elapsed_ms": round(s.elapsed_ms, 2),
                }
                for s in self.steps
            ],
            "tool_calls": [
                {
                    "tool_name": tc.tool_name,
                    "input_text": tc.input_text,
                    "output": tc.output[:500] + "..." if len(tc.output) > 500 else tc.output,
                    "success": tc.success,
                    "duration_ms": round(tc.duration_ms, 2),
                    "error": tc.error,
                }
                for tc in self.tool_calls
            ],
            "final_answer": self.final_answer,
            "success": self.success,
            "total_ms": round(self.total_ms, 2),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Tools
# ─────────────────────────────────────────────────────────────────────────────
class RetrieverTool:
    """Retrieves relevant document chunks from the RAG pipeline."""

    name = "retriever"
    description = "Retrieves relevant factual context from the MLOps knowledge base."

    def __init__(self, pipeline: RAGPipeline, top_k: int = DEFAULT_TOP_K):
        self.pipeline = pipeline
        self.top_k = top_k

    def run(self, query: str) -> ToolResult:
        t0 = time.perf_counter()
        try:
            chunks = self.pipeline.retrieve(query, k=self.top_k)
            context_parts = []
            for i, chunk in enumerate(chunks, 1):
                context_parts.append(
                    f"[{i}] Source: {chunk['title']} (score={chunk['score']:.3f})\n{chunk['text']}"
                )
            output = "\n\n".join(context_parts) if context_parts else "No relevant context found."
            duration_ms = (time.perf_counter() - t0) * 1000
            return ToolResult(
                tool_name=self.name,
                input_text=query,
                output=output,
                success=True,
                duration_ms=duration_ms,
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - t0) * 1000
            return ToolResult(
                tool_name=self.name,
                input_text=query,
                output="",
                success=False,
                duration_ms=duration_ms,
                error=str(exc),
            )


class SummarizerTool:
    """Summarizes retrieved context into concise bullet points."""

    name = "summarizer"
    description = "Summarizes retrieved content into a concise bullet-point summary."

    def __init__(
        self,
        pipeline: RAGPipeline,
        ollama_base_url: str = OLLAMA_BASE_URL,
        ollama_model: str = OLLAMA_MODEL,
        top_k: int = DEFAULT_TOP_K,
    ):
        self.pipeline = pipeline
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        self.top_k = top_k

    def run(self, query: str) -> ToolResult:
        t0 = time.perf_counter()
        try:
            chunks = self.pipeline.retrieve(query, k=self.top_k)
            if not chunks:
                return ToolResult(
                    tool_name=self.name,
                    input_text=query,
                    output="No relevant content found to summarize.",
                    success=True,
                    duration_ms=(time.perf_counter() - t0) * 1000,
                )

            context = "\n\n".join(
                f"Source: {c['title']}\n{c['text']}" for c in chunks
            )
            prompt = (
                "You are a concise technical writer. Using ONLY the context below, "
                "produce a 4-6 bullet-point summary answering the question.\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {query}\n\n"
                "Summary (bullet points):"
            )
            output = ollama_generate(prompt, base_url=self.ollama_base_url, model=self.ollama_model)
            duration_ms = (time.perf_counter() - t0) * 1000
            return ToolResult(
                tool_name=self.name,
                input_text=query,
                output=output,
                success=True,
                duration_ms=duration_ms,
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - t0) * 1000
            return ToolResult(
                tool_name=self.name,
                input_text=query,
                output="",
                success=False,
                duration_ms=duration_ms,
                error=str(exc),
            )


# ─────────────────────────────────────────────────────────────────────────────
# Agent Controller
# ─────────────────────────────────────────────────────────────────────────────
class AgentController:
    """
    ReAct-style agent that uses an LLM to route between tools.
    Decision flow: thought → (LLM routing) → tool action → observation → answer.
    """

    ROUTER_PROMPT_TEMPLATE = (
        "You are an AI assistant that routes questions to the correct tool.\n\n"
        "Available tools:\n"
        "  - retriever: Use for factual questions that need specific information from the knowledge base.\n"
        "  - summarizer: Use for questions asking for a summary, overview, or brief explanation.\n"
        "  - finish: Use when you already have enough information to answer and no tool is needed.\n\n"
        "Question: {query}\n\n"
        "Respond with ONLY one word — the tool name: retriever, summarizer, or finish."
    )

    def __init__(
        self,
        pipeline: RAGPipeline,
        ollama_base_url: str = OLLAMA_BASE_URL,
        ollama_model: str = OLLAMA_MODEL,
        max_steps: int = MAX_STEPS,
    ):
        self.pipeline = pipeline
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model
        self.max_steps = max_steps

        self.retriever = RetrieverTool(pipeline)
        self.summarizer = SummarizerTool(
            pipeline, ollama_base_url=ollama_base_url, ollama_model=ollama_model
        )
        self.tools = {self.retriever.name: self.retriever, self.summarizer.name: self.summarizer}

    def _route(self, query: str) -> str:
        """Use LLM to choose a tool; fall back to keyword heuristics on error."""
        router_prompt = self.ROUTER_PROMPT_TEMPLATE.format(query=query)
        raw = ollama_generate(
            router_prompt, base_url=self.ollama_base_url, model=self.ollama_model
        ).lower().strip()

        # Extract first word in case model returns more text
        first_word = raw.split()[0] if raw.split() else ""
        if first_word in ("retriever", "summarizer", "finish"):
            return first_word

        # Heuristic fallback
        q_lower = query.lower()
        if any(w in q_lower for w in ("summarize", "summary", "brief", "overview", "outline")):
            return "summarizer"
        return "retriever"

    def _generate_final_answer(self, query: str, context: str) -> str:
        """Generate the final grounded answer given accumulated context."""
        prompt = (
            "You are a knowledgeable MLOps assistant. Using the context below, "
            "provide a clear and accurate answer to the question. If the context "
            "does not contain the answer, say so explicitly.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )
        return ollama_generate(prompt, base_url=self.ollama_base_url, model=self.ollama_model)

    def run(self, task_id: str, query: str) -> AgentTrace:
        """Execute the agent loop for a single query and return a full trace."""
        t_start = time.perf_counter()
        trace = AgentTrace(
            trace_id=str(uuid.uuid4())[:8],
            task_id=task_id,
            query=query,
        )

        accumulated_context = ""
        step = 0

        while step < self.max_steps:
            elapsed = (time.perf_counter() - t_start) * 1000
            step += 1

            # ── Thought ───────────────────────────────────────────────────────
            thought = f"Step {step}: Determining how to answer: '{query}'"
            trace.add_step("thought", thought, elapsed)

            # ── Action: Route ─────────────────────────────────────────────────
            tool_name = self._route(query)
            elapsed = (time.perf_counter() - t_start) * 1000
            trace.add_step("action", f"Routing to tool: {tool_name}", elapsed)

            if tool_name == "finish":
                break

            # ── Run Tool ──────────────────────────────────────────────────────
            tool = self.tools.get(tool_name)
            if tool is None:
                trace.add_step("observation", f"Unknown tool '{tool_name}', stopping.", elapsed)
                break

            tool_result = tool.run(query)
            trace.tool_calls.append(tool_result)
            elapsed = (time.perf_counter() - t_start) * 1000

            # ── Observation ───────────────────────────────────────────────────
            if tool_result.success:
                accumulated_context = tool_result.output
                obs = f"Tool '{tool_name}' returned {len(tool_result.output)} chars of context."
            else:
                obs = f"Tool '{tool_name}' failed: {tool_result.error}"

            trace.add_step("observation", obs, elapsed)

            # Agent terminates after one successful tool call (single-hop for this milestone)
            if tool_result.success:
                break

        # ── Final Answer ──────────────────────────────────────────────────────
        elapsed = (time.perf_counter() - t_start) * 1000
        if accumulated_context:
            final_answer = self._generate_final_answer(query, accumulated_context)
        else:
            final_answer = (
                "I could not find sufficient information in the knowledge base to answer this question."
            )

        trace.add_step("answer", final_answer, elapsed)
        trace.final_answer = final_answer
        trace.success = bool(accumulated_context)
        trace.total_ms = (time.perf_counter() - t_start) * 1000

        return trace


# ─────────────────────────────────────────────────────────────────────────────
# Main — Run agent evaluation on all 10 tasks
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 70)
    print("Milestone 6 — Part 2: Multi-Tool Agent Evaluation")
    print("=" * 70)

    # Build RAG pipeline
    pipeline = RAGPipeline()
    pipeline.build_index(DOCUMENTS)

    agent = AgentController(pipeline)

    # Create traces directory
    os.makedirs(TRACES_DIR, exist_ok=True)

    task_results = []
    for task in EVAL_TASKS:
        task_id = task["task_id"]
        query = task["query"]
        print(f"\n[{task_id}] {query[:70]}...")

        trace = agent.run(task_id=task_id, query=query)

        # Save individual trace
        trace_path = os.path.join(TRACES_DIR, f"{task_id}.json")
        with open(trace_path, "w") as f:
            json.dump(trace.to_dict(), f, indent=2)

        # Track actual vs expected tool
        actual_tools = [tc.tool_name for tc in trace.tool_calls]
        expected = task["expected_tool"]
        correct_routing = expected in actual_tools if actual_tools else False

        result_summary = {
            "task_id": task_id,
            "query": query,
            "category": task["category"],
            "expected_tool": expected,
            "actual_tools": actual_tools,
            "correct_routing": correct_routing,
            "success": trace.success,
            "total_ms": round(trace.total_ms, 2),
            "n_steps": len(trace.steps),
        }
        task_results.append(result_summary)

        status = "✓" if trace.success else "✗"
        routing_ok = "✓" if correct_routing else "✗"
        print(
            f"  {status} Success  {routing_ok} Routing ({actual_tools})  "
            f"{trace.total_ms:.0f}ms  → {trace_path}"
        )

    # Aggregate stats
    n_success = sum(1 for r in task_results if r["success"])
    n_correct_routing = sum(1 for r in task_results if r["correct_routing"])
    avg_ms = sum(r["total_ms"] for r in task_results) / len(task_results)

    aggregate = {
        "total_tasks": len(task_results),
        "success_rate": round(n_success / len(task_results), 4),
        "routing_accuracy": round(n_correct_routing / len(task_results), 4),
        "avg_total_ms": round(avg_ms, 2),
    }

    print(f"\nAggregate Results:")
    print(f"  Success Rate:     {aggregate['success_rate']:.0%} ({n_success}/{len(task_results)})")
    print(f"  Routing Accuracy: {aggregate['routing_accuracy']:.0%} ({n_correct_routing}/{len(task_results)})")
    print(f"  Avg Latency:      {aggregate['avg_total_ms']:.0f} ms")

    # Save aggregated results
    output = {
        "per_task": task_results,
        "aggregate": aggregate,
    }
    with open("agent_eval_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nResults saved to agent_eval_results.json")
    print(f"Individual traces saved to {TRACES_DIR}/task_XX.json")
