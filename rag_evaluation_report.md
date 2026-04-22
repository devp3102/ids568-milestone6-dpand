# RAG Pipeline Evaluation Report

**Milestone 6 — Part 1 | IDS 568 MLOps**

---

## 1. Corpus and Chunking Design

### Document Corpus

The evaluation corpus consists of 8 documents covering core MLOps topics: MLOps fundamentals, model training pipelines, feature engineering and feature stores, model deployment and serving, model monitoring and data drift, Retrieval-Augmented Generation, vector databases and embeddings, and CI/CD for machine learning. Each document is approximately 700–900 characters, written as concise reference material matching the semantic density typical of technical documentation.

### Chunking Strategy

The `TextChunker` class implements a recursive character splitter with the separator hierarchy: `["\n\n", "\n", ". ", " ", ""]`. This priority ordering ensures splits occur at the most semantically meaningful boundaries first (paragraph → sentence → word → character), minimizing mid-sentence truncation.

**Chosen defaults: `chunk_size=512`, `chunk_overlap=64`**

The rationale for 512/64:

- A 512-character chunk captures 2–4 complete sentences, preserving enough context for a retriever to understand what the chunk is about without diluting relevance with unrelated content.
- A 64-character overlap (approximately one sentence tail) ensures that cross-boundary semantic content — such as a conclusion sentence referencing a prior concept — is not lost.
- Compared to 256/32: smaller chunks create more granular index entries (48 chunks vs. 24) and achieve higher precision@5 (0.844 vs. 0.622), but at the cost of context fragmentation — related sentences are split across chunk boundaries.
- Compared to 1024/128: larger chunks retain more context per chunk (16 chunks total) but introduce more off-topic content within each chunk, significantly degrading precision@5 (0.400 vs. 0.622).

---

## 2. Retrieval Metrics (chunk_size=512, k=5)

### Per-Query Results

| Query ID | Question Summary | P@5 | R@5 | MRR | Retrieval ms | Generation ms |
|----------|------------------|-----|-----|-----|--------------|---------------|
| q1 | What is MLOps? | 0.600 | 1.000 | 1.000 | 1,994 | 57,843 |
| q2 | Feature store + training-serving skew | 0.600 | 1.000 | 1.000 | 1,071 | 16,051 |
| q3 | Deployment strategies | 0.400 | 1.000 | 1.000 | 1,377 | 13,869 |
| q4 | How does RAG reduce hallucination? | 0.600 | 1.000 | 1.000 | 1,641 | 21,487 |
| q5 | Data drift detection tools | 0.600 | 1.000 | 1.000 | 743 | 21,040 |
| q6 | CI/CD pipeline stages | 0.600 | 1.000 | 1.000 | 4,429 | 18,416 |
| q7 | FAISS cosine similarity | 0.600 | 1.000 | 1.000 | 1,762 | 20,129 |
| q8 | Experiment tracking tools | 0.600 | 1.000 | 1.000 | 2,415 | 24,217 |
| q9 | Chunking effects on retrieval (multi-doc) | 1.000 | 1.000 | 1.000 | 3,029 | 19,703 |
| q10 | GPT-4 learning rate (out-of-scope) | 0.000 | — | 0.000 | 1,566 | 17,002 |

**Aggregate (9 in-scope queries):**

| Metric | Value |
|--------|-------|
| Avg Precision@5 | 0.622 |
| Avg Recall@5 | 1.000 |
| Avg MRR | 1.000 |
| Avg Retrieval Latency | 2,003 ms |
| Avg Generation Latency | 22,976 ms |

### Observations

- **MRR = 1.000**: The first retrieved chunk for every in-scope query came from the correct source document. The FAISS cosine similarity ranking consistently places the most relevant chunk at position 1.
- **Recall@5 = 1.000**: All relevant documents were found within the top-5 results for every in-scope query, including q9 which required retrieving two distinct documents.
- **Precision@5 = 0.622 average**: Lower than recall because the same document is split into 2–3 chunks and multiple chunks from the same source fill the top-5 slots. For example, q1 retrieves `mlops_intro` at positions 1, 2, and 3 (three overlapping chunks), then `cicd_ml` at positions 4 and 5 — only 3 of 5 retrieved chunks are from the relevant document.

---

## 3. Chunk-Size Comparison

| Configuration | Chunks Created | Avg P@5 | Avg R@5 | Avg MRR | Avg Retrieval ms |
|---------------|----------------|---------|---------|---------|-----------------|
| chunk_size=256, overlap=32 | 48 | 0.844 | 1.000 | 1.000 | 1,978 |
| **chunk_size=512, overlap=64** | **24** | **0.622** | **1.000** | **1.000** | **2,064** |
| chunk_size=1024, overlap=128 | 16 | 0.400 | 1.000 | 1.000 | 1,930 |

**Key finding**: All three configurations achieve perfect MRR (1.000) and recall (1.000), meaning the relevant document is always retrieved somewhere in the top-5. The chunk size primarily affects precision — smaller chunks score higher on precision because each chunk is more focused on a single topic, reducing cross-topic contamination in the top-k list. Despite lower precision, 512/64 was chosen as the default because it better preserves sentence-level context within each chunk, which improves the quality of the generated answer even when precision is slightly lower.

---

## 4. Grounding Analysis

### Faithfulness Evaluation

Responses from the LLM (mistral:7b-instruct via Ollama) were qualitatively evaluated across all in-scope queries. With the system prompt instructing the model to "Answer ONLY from the provided context," the model consistently:

- Cited source material accurately for all 9 in-scope queries.
- Refrained from introducing information not present in the retrieved chunks.
- Correctly refused to answer q10 with an explicit out-of-scope statement: *"The provided context does not contain enough information to answer the question about the optimal learning rate for training GPT-4 on a custom dataset."*

### Hallucination Analysis

**q10 (out-of-scope)**: The retriever returned 5 weakly related chunks (scores 0.21–0.36) from `model_training`, `monitoring_drift`, `rag_overview`, and `feature_engineering`. Even with these low-relevance chunks in context, the LLM correctly identified the topic mismatch and declined to speculate. This demonstrates proper grounding behavior.

**q3 (partial context)**: The answer correctly identified blue-green deployment, canary releases, and shadow deployment, but the phrasing — *"Referenced from sources [1], [3]"* — shows the model referencing chunk indices rather than synthesizing cleanly. This is a minor formatting artifact from how chunk indices are presented in the prompt, not a hallucination.

---

## 5. Error Attribution Framework

Errors in RAG systems fall into two categories:

**Retrieval failures** occur when the correct document is not in the top-k results. Detectable via Recall@k = 0. In this evaluation, retrieval recall was perfect (1.000) for all in-scope queries — no retrieval failures observed. The corpus is small (8 documents, 24 chunks at default settings) so FAISS exact search reliably finds the relevant document.

**Generation failures** occur when the correct document is retrieved but the LLM generates an inaccurate answer. All answers for in-scope queries were factually grounded in the retrieved content. The only notable generation behavior was q10's correct refusal, which is the expected behavior for out-of-scope queries.

---

## 6. Latency Profile

| Component | Measured Latency |
|-----------|-----------------|
| FAISS retrieval + query embedding | 743 – 4,429 ms (avg 2,003 ms) |
| Ollama generation (mistral:7b-instruct, CPU) | 13,869 – 57,843 ms (avg 22,976 ms) |
| Total per query | 15,246 – 59,837 ms (avg 24,978 ms) |

Retrieval latency variance (743–4,429 ms) is dominated by the sentence-transformer encoding time, which varies with system load. The FAISS search itself is sub-millisecond. Generation latency is high (avg ~23 seconds) due to CPU-only inference — on GPU hardware (e.g., RTX 3090), expected generation latency would drop to approximately 1–3 seconds.
