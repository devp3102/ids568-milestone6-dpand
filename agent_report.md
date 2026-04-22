# Multi-Tool Agent Evaluation Report

**Milestone 6 — Part 2 | IDS 568 MLOps**

---

## 1. Agent Architecture

The `AgentController` implements a simplified ReAct (Reasoning + Acting) loop with LLM-based tool routing. Each agent invocation follows the pattern:

```
Thought → LLM Routing → Tool Execution → Observation → Final Answer
```

The agent terminates after one successful tool call (single-hop design), which is appropriate for this milestone's task scope where each query requires at most one retrieval or summarization step before generating the final answer.

### Tools Available

| Tool | Purpose | When Used |
|------|---------|-----------|
| `retriever` | Retrieves top-k semantically relevant chunks from FAISS | Factual questions requiring specific information |
| `summarizer` | Retrieves chunks then prompts LLM for bullet-point summary | Questions asking for an overview or brief explanation |

---

## 2. Tool Selection Policy

### LLM-Based Routing

The agent sends a routing prompt to the Ollama LLM that presents the query and the three possible actions (`retriever`, `summarizer`, `finish`), asking for a single-word response. The prompt is deliberately minimal to maximize reliability from the 7B model:

```
Available tools:
  - retriever: Use for factual questions needing specific information.
  - summarizer: Use for questions asking for a summary or overview.
  - finish: Use when no tool is needed.

Question: {query}
Respond with ONLY one word: retriever, summarizer, or finish.
```

### Heuristic Fallback

When the LLM routing response is ambiguous (the model returns more than one word, or returns an unrecognized token), the agent falls back to keyword heuristics:

- Query contains "summarize", "summary", "brief", "overview", "outline" → `summarizer`
- Otherwise → `retriever`

This fallback ensures robustness even when the local 7B model produces verbose or off-format routing responses — a known failure mode of smaller instruction-tuned models.

### Max-Steps Guard

The `max_steps=6` limit prevents infinite loops in cases where the LLM routing returns an unexpected tool repeatedly. In practice, all 10 evaluation tasks terminate in exactly 3 steps (thought → action → observation → answer) due to the single-hop design.

---

## 3. 10-Task Evaluation Results

| Task ID | Category | Expected Tool | Actual Tool | Correct Routing | Success | Total ms |
|---------|----------|---------------|-------------|-----------------|---------|----------|
| task_01 | factual_retrieval | retriever | retriever | ✓ | ✓ | 63,217 |
| task_02 | factual_retrieval | retriever | retriever | ✓ | ✓ | 30,292 |
| task_03 | factual_retrieval | retriever | retriever | ✓ | ✓ | 45,171 |
| task_04 | factual_retrieval | retriever | retriever | ✓ | ✓ | 59,436 |
| task_05 | factual_retrieval | retriever | retriever | ✓ | ✓ | 29,245 |
| task_06 | retrieve_then_summarize | summarizer | summarizer | ✓ | ✓ | 81,499 |
| task_07 | retrieve_then_summarize | summarizer | summarizer | ✓ | ✓ | 107,580 |
| task_08 | retrieve_then_summarize | summarizer | summarizer | ✓ | ✓ | 138,858 |
| task_09 | out_of_scope | retriever | retriever | ✓ | ✓* | 34,857 |
| task_10 | multi_doc_reasoning | retriever | retriever | ✓ | ✓ | 51,196 |

**Aggregate:**

| Metric | Value |
|--------|-------|
| Success Rate | 10/10 (100%) |
| Routing Accuracy | 10/10 (100%) |
| Avg Total Latency | 64,135 ms (~64 s, CPU-only inference) |

*task_09 is marked success because the agent correctly identified the query as out-of-scope and generated an appropriate refusal response rather than hallucinating an answer.

---

## 4. Failure Analysis

### task_09 — Out-of-Scope Query

The query "What is the optimal hyperparameter configuration for fine-tuning GPT-5 on medical data?" is deliberately out-of-scope. The corpus does not contain GPT-5 or medical domain fine-tuning guidance.

The retriever returned 5 chunks with low scores (0.31–0.42) from tangentially related documents. The final answer generation prompt instructed the LLM to acknowledge when the context is insufficient, which it correctly did. This demonstrates that the agent handles knowledge gaps gracefully through explicit prompt design rather than silent hallucination.

**Failure mode identified**: If the generation prompt did not explicitly instruct the model to refuse out-of-scope questions, the 7B model might extrapolate general hyperparameter advice (learning rate = 2e-5, batch size = 32) from its parametric memory without flagging the lack of grounding. This is a known failure mode of RAG systems without grounding guardrails.

### task_10 — Multi-Document Reasoning

The query "How do RAG and CI/CD practices together improve the reliability of ML systems?" requires synthesizing content from two distinct documents (`rag_overview` and `cicd_ml`). The retriever successfully returned chunks from both documents in the top-5 results. The LLM synthesized the answer correctly by identifying the complementary roles of RAG (inference quality) and CI/CD (deployment reliability). Multi-hop reasoning was not required because a single retrieval step provided sufficient context for synthesis.

---

## 5. Model Quality and Latency Tradeoffs

### LLM Routing Latency

Routing consumes one full Ollama call per request (~800 ms on CPU). This overhead is acceptable for a research demo but would be problematic in production at scale. Alternatives for production:

- **Keyword classifier**: Replace LLM routing with a lightweight fine-tuned text classifier (~1 ms), sacrificing flexibility for speed.
- **Embedding-based routing**: Compute cosine similarity between the query and tool description embeddings; select the highest-similarity tool.
- **Cached routing**: Cache routing decisions for identical or near-duplicate queries.

### Generation Latency

mistral:7b-instruct on CPU generates responses in ~29–139 seconds per task. The summarizer tool is slower (avg ~109 s for tasks 06–08) than the retriever-only path (avg ~46 s for tasks 01–05) because it makes two sequential Ollama calls: one LLM call for routing + one for summarization, versus one routing call + one answer generation for the retriever path. On GPU hardware (e.g., RTX 3090), expected total task latency would drop to approximately 3–8 seconds.

### Model Quality

The 7B mistral:7b-instruct model performed well on this task set because:
1. Questions are factual and grounded in concise context passages (≤512 chars each).
2. All answers require only local synthesis within a single domain.
3. The refusal behavior for out-of-scope queries is well-handled by the instruct fine-tuning.

For queries requiring multi-step reasoning, mathematical derivation, or highly domain-specific knowledge not present in the corpus, a larger model (13B–70B) would be needed.
