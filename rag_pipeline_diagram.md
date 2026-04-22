# RAG Pipeline Architecture Diagram

## Offline Indexing Phase

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        OFFLINE INDEXING PHASE                           │
│                     (run once, build the index)                         │
└─────────────────────────────────────────────────────────────────────────┘

  ┌──────────────┐
  │  Raw         │
  │  Documents   │  8 MLOps-domain text documents
  │  (8 docs)    │
  └──────┬───────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────┐
  │                    TextChunker                               │
  │                                                              │
  │  Recursive Character Splitter                                │
  │  Separators (in priority order):                             │
  │    1. "\n\n"  (paragraph boundary)                           │
  │    2. "\n"    (line boundary)                                │
  │    3. ". "    (sentence boundary)                            │
  │    4. " "     (word boundary)                                │
  │    5. ""      (character-level fallback)                     │
  │                                                              │
  │  chunk_size=512, chunk_overlap=64                            │
  └──────┬───────────────────────────────────────────────────────┘
         │  N chunks (typically 2–5 per document)
         ▼
  ┌──────────────────────────────────────────────────────────────┐
  │                 Sentence-Transformer Encoder                 │
  │                                                              │
  │  Model: all-MiniLM-L6-v2                                     │
  │  Output: 384-dimensional float32 vectors                     │
  │  Batch size: 32                                              │
  │                                                              │
  │  → L2 normalization applied (enables cosine similarity)      │
  └──────┬───────────────────────────────────────────────────────┘
         │  embeddings: [N × 384] float32 array
         ▼
  ┌──────────────────────────────────────────────────────────────┐
  │                  FAISS IndexFlatIP                           │
  │                                                              │
  │  Inner-product index on L2-normalized vectors                │
  │  = exact cosine similarity search                            │
  │  index.add(embeddings)  → N vectors stored                   │
  └──────────────────────────────────────────────────────────────┘
```

---

## Online Query Phase

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        ONLINE QUERY PHASE                               │
│                    (runs on every user request)                         │
└─────────────────────────────────────────────────────────────────────────┘

  ┌──────────────┐
  │  User Query  │  "What is MLOps and why is it important?"
  └──────┬───────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────┐
  │             Query Embedding (same encoder)                   │
  │                                                              │
  │  all-MiniLM-L6-v2 → 384-dim vector                           │
  │  L2 normalization applied                                    │
  └──────┬───────────────────────────────────────────────────────┘
         │  q_emb: [1 × 384] float32
         ▼
  ┌──────────────────────────────────────────────────────────────┐
  │              FAISS Similarity Search                         │
  │                                                              │
  │  index.search(q_emb, k=5)                                    │
  │  Returns: top-k chunk indices + cosine similarity scores     │
  └──────┬───────────────────────────────────────────────────────┘
         │  top-k chunks with scores
         ▼
  ┌──────────────────────────────────────────────────────────────┐
  │              Retrieved Chunks (k=5)                          │
  │                                                              │
  │  [1] Source: Introduction to MLOps  (score=0.891)            │
  │  [2] Source: Model Monitoring        (score=0.612)           |
  │  [3] Source: CI/CD for ML            (score=0.534)           │
  │  ...                                                         │
  └──────┬───────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────┐
  │              Prompt Construction                             │
  │                                                              │
  │  System: "Answer ONLY from the provided context..."          │
  │  Context: [chunk 1 text] [chunk 2 text] ...                  │
  │  Question: {user query}                                      │
  └──────┬───────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────────────────────────────────────────────────────┐
  │              Ollama LLM (mistral:7b-instruct)                │
  │                                                              │
  │  POST http://localhost:11434/api/generate                    │
  │  {"model": "mistral:7b-instruct", "stream": false}           │
  └──────┬───────────────────────────────────────────────────────┘
         │
         ▼
  ┌──────────────┐
  │  Grounded    │  Answer cites only retrieved context;
  │  Answer      │  hallucination is minimized by design.
  └──────────────┘
```

---

## Chunking Strategy Comparison

```
  Document Text (800 chars example)
  ├── chunk_size=256, overlap=32  →  ~4 chunks  (precise, may lose cross-sentence context)
  ├── chunk_size=512, overlap=64  →  ~2 chunks  (balanced — default choice)
  └── chunk_size=1024, overlap=128 → ~1 chunk   (broad context, lower recall precision)

  Trade-off:
    Smaller chunks → higher precision@k, lower recall@k (narrow matches)
    Larger chunks  → lower precision@k, higher recall@k (broad context retained)
    512/64 gives best MRR in experiments with this corpus.
```

---

## Evaluation Metrics

```
  For each query q with relevant set R and retrieved set Retrieved[q]:

  Precision@k  =  |Retrieved[q][:k] ∩ R| / k
  Recall@k     =  |Retrieved[q][:k] ∩ R| / |R|
  RR           =  1 / rank_of_first_relevant_result
  MRR          =  mean(RR) over all in-scope queries

  Latency breakdown:
  ┌────────────────┬──────────────────────────────────────────┐
  │ retrieval_ms   │ FAISS search + embedding encode          │
  │ generation_ms  │ Ollama LLM call (network + inference)    │
  │ total_ms       │ retrieval_ms + generation_ms             │
  └────────────────┴──────────────────────────────────────────┘
```
