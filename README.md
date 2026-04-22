# Milestone 6 — RAG & Agentic Pipeline

**IDS 568 MLOps | NetID: dpand**

---

## Overview

This project implements two production-oriented components:

1. **Part 1 — RAG Pipeline**: A Retrieval-Augmented Generation system using FAISS for vector search, sentence-transformers for embeddings, and a local Ollama LLM for grounded answer generation.

2. **Part 2 — Multi-Tool Agent**: A ReAct-style agent controller that uses LLM-based tool routing to decide between a retriever tool and a summarizer tool, with full JSON trace logging.

---

## Repository Structure

```
ids568-milestone6-dpand/
├── rag_pipeline.py          # Part 1: RAG implementation + evaluation runner
├── agent_controller.py      # Part 2: Agent controller + evaluation runner
├── requirements.txt         # Python dependencies (pinned)
├── README.md                # This file
├── rag_pipeline_diagram.md  # ASCII architecture diagrams
├── rag_evaluation_report.md # Part 1 analysis report
├── agent_report.md          # Part 2 analysis report
└── agent_traces/            # Per-task JSON traces (task_01.json – task_10.json)
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai) installed and running locally

### 1. Start Ollama and pull the model

```bash
# Start Ollama server (runs on http://localhost:11434 by default)
ollama serve

# In a separate terminal, pull the model
ollama pull mistral:7b-instruct
```

Verify it works:
```bash
ollama run mistral:7b-instruct "Hello, what is MLOps?"
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **Note**: `faiss-cpu` requires numpy < 2.0 in some environments. If you see a numpy compatibility error, run:
> `pip install "numpy<2.0"` then re-install faiss-cpu.

### 3. Run Part 1 — RAG Pipeline

```bash
python rag_pipeline.py
```

This will:
- Load the embedding model (all-MiniLM-L6-v2, ~22 MB, downloaded on first run)
- Build the FAISS index from 8 MLOps documents
- Evaluate 10 queries and print P@5, R@5, MRR, and latency per query
- Run a chunk-size comparison (256 / 512 / 1024)
- Save all results to `rag_eval_results.json`

### 4. Run Part 2 — Agent Controller

```bash
python agent_controller.py
```

This will:
- Build the RAG pipeline (same as Part 1)
- Run 10 evaluation tasks through the multi-tool agent
- Print routing decisions and success/failure per task
- Save per-task traces to `agent_traces/task_XX.json`
- Save aggregate results to `agent_eval_results.json`

---

## Example Usage

### Query the RAG pipeline directly

```python
from rag_pipeline import RAGPipeline, DOCUMENTS

pipeline = RAGPipeline()
pipeline.build_index(DOCUMENTS)

result = pipeline.query("How does a feature store prevent training-serving skew?")
print(result["answer"])
print(f"Retrieval: {result['latency']['retrieval_ms']:.1f} ms")
print(f"Generation: {result['latency']['generation_ms']:.1f} ms")
```

### Run the agent on a custom query

```python
from rag_pipeline import RAGPipeline, DOCUMENTS
from agent_controller import AgentController

pipeline = RAGPipeline()
pipeline.build_index(DOCUMENTS)

agent = AgentController(pipeline)
trace = agent.run(task_id="custom_01", query="What deployment strategies reduce risk?")

print(trace.final_answer)
print(f"Tool used: {[tc.tool_name for tc in trace.tool_calls]}")
print(f"Total time: {trace.total_ms:.0f} ms")
```

---

## Architecture Summary

### RAG Pipeline

```
Documents → TextChunker → SentenceTransformer → FAISS IndexFlatIP
                                                       ↓
Query → SentenceTransformer → L2 normalize → FAISS search → Top-k chunks
                                                                    ↓
                                              Prompt + Context → Ollama LLM → Answer
```

### Agent Controller

```
Query → LLM Router (Ollama) → {retriever | summarizer | finish}
              ↓
        Tool Execution → Observation → Final Answer Generation (Ollama)
              ↓
        JSON Trace Saved
```

---

## Configuration

| Parameter | Default | Location |
|-----------|---------|----------|
| Embedding model | `all-MiniLM-L6-v2` | `rag_pipeline.py:EMBED_MODEL_NAME` |
| Ollama model | `mistral:7b-instruct` | `rag_pipeline.py:OLLAMA_MODEL` |
| Ollama base URL | `http://localhost:11434` | `rag_pipeline.py:OLLAMA_BASE_URL` |
| Chunk size | `512` | `rag_pipeline.py:DEFAULT_CHUNK_SIZE` |
| Chunk overlap | `64` | `rag_pipeline.py:DEFAULT_CHUNK_OVERLAP` |
| Top-k retrieval | `5` | `rag_pipeline.py:DEFAULT_TOP_K` |
| Agent max steps | `6` | `agent_controller.py:MAX_STEPS` |

To swap the LLM (e.g., use llama3):
```python
pipeline = RAGPipeline(ollama_model="llama3:8b")
```

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `faiss-cpu` | 1.9.0.post1 | Vector similarity search |
| `sentence-transformers` | 2.7.0 | Text embeddings (all-MiniLM-L6-v2) |
| `numpy` | 1.26.4 | Numerical operations, L2 normalization |
| `requests` | 2.32.3 | Ollama REST API calls |

The LLM (mistral:7b-instruct, ~4.1 GB) is served locally by Ollama — no proprietary API keys required.

---

## Known Limitations

- **CPU inference is slow**: Generation takes ~13–58 seconds per query on CPU (measured avg ~23s for RAG, ~64s per agent task including routing call). On GPU (e.g., RTX 3090), expect ~1–3 seconds.
- **Small corpus**: 8 documents is sufficient for demonstrating the pipeline but a production system would index thousands of documents.
- **Single-hop agent**: The agent terminates after one tool call. Multi-hop reasoning (e.g., retrieve → summarize) is not implemented but the architecture supports it via the `max_steps` loop.
- **Ollama required**: The system requires Ollama running locally. If Ollama is not available, generation returns `[ERROR: Ollama not running. Start with: ollama serve]` gracefully.
