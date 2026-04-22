import json
import time
import hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

import numpy as np
import requests
import faiss
from sentence_transformers import SentenceTransformer

# Configuration
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "mistral:7b-instruct"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 64
DEFAULT_TOP_K = 5

# MLOps Document Corpus (8 documents)
DOCUMENTS = [
    {
        "doc_id": "mlops_intro",
        "title": "Introduction to MLOps",
        "text": (
            "MLOps, short for Machine Learning Operations, is a set of practices that combines "
            "machine learning, DevOps, and data engineering to deploy and maintain ML models in "
            "production reliably and efficiently. MLOps addresses the full lifecycle of ML systems: "
            "from data collection and model training to deployment, monitoring, and retraining. "
            "The core goal of MLOps is to reduce the time to deploy new ML models and improve the "
            "quality and reliability of production ML systems. Key pillars of MLOps include "
            "continuous integration (CI), continuous delivery (CD), and continuous training (CT). "
            "Unlike traditional software, ML systems have unique challenges: data drift, model decay, "
            "and the need for reproducibility. MLOps practices include version control for data and "
            "models, automated testing pipelines, model registries, and feature stores. Organizations "
            "adopting MLOps typically see significant reductions in time-to-production and improved "
            "collaboration between data scientists and engineers. Common MLOps platforms include "
            "MLflow, Kubeflow, SageMaker, and Vertex AI."
        ),
    },
    {
        "doc_id": "model_training",
        "title": "Model Training Pipelines",
        "text": (
            "Model training pipelines are automated workflows that orchestrate the steps required to "
            "train, evaluate, and register machine learning models. A typical training pipeline "
            "includes data ingestion, preprocessing, feature engineering, model training, hyperparameter "
            "tuning, evaluation, and model registration. Pipeline orchestration tools such as Apache "
            "Airflow, Kubeflow Pipelines, and Prefect are commonly used to schedule and monitor these "
            "workflows. Containerization with Docker ensures that training environments are reproducible "
            "across different machines. Experiment tracking tools like MLflow log hyperparameters, "
            "metrics, and artifacts for every training run, enabling comparison and reproducibility. "
            "Distributed training frameworks such as PyTorch's DistributedDataParallel (DDP) and "
            "Horovod allow models to be trained across multiple GPUs or machines. Hyperparameter "
            "optimization tools like Optuna, Ray Tune, and Weights & Biases Sweeps automate the "
            "search for optimal model configurations. Cross-validation and stratified sampling are "
            "critical for unbiased performance estimates during training."
        ),
    },
    {
        "doc_id": "feature_engineering",
        "title": "Feature Engineering and Feature Stores",
        "text": (
            "Feature engineering is the process of transforming raw data into informative features "
            "that improve model performance. Common techniques include normalization, one-hot encoding, "
            "log transforms, interaction features, and time-based aggregations. Feature stores are "
            "centralized repositories that store, version, and serve features for both training and "
            "inference, ensuring consistency and reducing duplication. Popular feature stores include "
            "Feast, Tecton, and Hopsworks. A key challenge in feature engineering is the training-serving "
            "skew problem, where features computed differently at training time versus serving time lead "
            "to degraded model performance. Feature stores solve this by providing a single source of "
            "truth for feature computations. Online feature stores serve features with low latency for "
            "real-time inference, while offline feature stores provide batch access for model training. "
            "Point-in-time correct joins are critical for time-series and temporal features to prevent "
            "data leakage. Automated feature generation tools like featuretools can create hundreds of "
            "candidate features from raw relational data."
        ),
    },
    {
        "doc_id": "deployment_serving",
        "title": "Model Deployment and Serving",
        "text": (
            "Model deployment is the process of making a trained machine learning model available for "
            "use in production. Serving infrastructure includes REST APIs (FastAPI, Flask), gRPC "
            "servers (TorchServe, TensorFlow Serving), and managed endpoints (SageMaker, Vertex AI). "
            "Containerization with Docker and orchestration with Kubernetes are standard practices for "
            "scalable, reproducible deployments. Deployment strategies include blue-green deployment, "
            "canary releases, and shadow deployment, each offering different tradeoffs in risk and "
            "complexity. Blue-green deployment maintains two identical environments and switches traffic "
            "between them for zero-downtime releases. Canary releases gradually route a small percentage "
            "of traffic to the new model to detect issues early. Shadow deployment runs the new model "
            "in parallel without affecting user-facing results, allowing safe comparison. Model serving "
            "optimizations include batching requests, quantization (INT8, FP16), and hardware "
            "accelerators (GPUs, TPUs). Latency and throughput SLAs must be defined and monitored "
            "continuously. A/B testing frameworks allow rigorous comparison of model versions in production."
        ),
    },
    {
        "doc_id": "monitoring_drift",
        "title": "Model Monitoring and Data Drift",
        "text": (
            "Model monitoring is the practice of tracking the performance and behavior of deployed ML "
            "models over time. Two primary failure modes in production ML are data drift and concept drift. "
            "Data drift occurs when the statistical distribution of input features changes between training "
            "and production. Concept drift occurs when the relationship between inputs and outputs changes, "
            "such as when customer behavior shifts. Statistical tests for drift detection include the "
            "Kolmogorov-Smirnov (KS) test for continuous features, the Population Stability Index (PSI), "
            "and Jensen-Shannon divergence. Model performance monitoring requires a feedback loop to "
            "collect ground truth labels for predictions made in production. Key metrics to monitor "
            "include prediction distribution, feature statistics, data quality (nulls, outliers), and "
            "business KPIs. Alerting thresholds should be set based on acceptable drift levels. Retraining "
            "triggers can be time-based (weekly retraining), performance-based (accuracy drops below "
            "threshold), or drift-based (statistical test detects significant shift). Tools for model "
            "monitoring include Evidently AI, WhyLogs, Arize AI, and Fiddler."
        ),
    },
    {
        "doc_id": "rag_overview",
        "title": "Retrieval-Augmented Generation (RAG)",
        "text": (
            "Retrieval-Augmented Generation (RAG) is a technique that enhances large language model "
            "responses by retrieving relevant context from an external knowledge base before generating "
            "an answer. RAG consists of two main phases: offline indexing and online retrieval. In the "
            "indexing phase, documents are split into chunks, embedded using a dense retrieval model, "
            "and stored in a vector database. In the query phase, the user query is embedded, and the "
            "most semantically similar document chunks are retrieved. These retrieved chunks are then "
            "prepended to the LLM prompt as context, grounding the model's response in factual content. "
            "RAG reduces hallucination by providing the model with relevant source material. It also "
            "allows knowledge to be updated without retraining the LLM. Chunking strategy significantly "
            "affects retrieval quality: smaller chunks are more precise but may lose context, while "
            "larger chunks retain context but may dilute relevance. Hybrid retrieval combining dense "
            "and sparse (BM25) retrieval often outperforms either approach alone. Evaluation metrics "
            "for RAG include precision@k, recall@k, Mean Reciprocal Rank (MRR), and faithfulness."
        ),
    },
    {
        "doc_id": "vector_databases",
        "title": "Vector Databases and Embeddings",
        "text": (
            "Vector databases are specialized data stores optimized for storing and querying high-dimensional "
            "embedding vectors. Unlike traditional databases that use exact matching, vector databases "
            "support approximate nearest neighbor (ANN) search, enabling semantic similarity queries. "
            "Popular vector databases include FAISS (Facebook AI Similarity Search), Pinecone, Weaviate, "
            "Qdrant, Chroma, and Milvus. FAISS is a library for efficient similarity search and clustering "
            "of dense vectors, supporting both exact (IndexFlatL2, IndexFlatIP) and approximate "
            "(IndexIVFFlat, IndexHNSW) search. Embeddings are dense vector representations of data "
            "(text, images, audio) produced by neural network encoders. For text, sentence-transformer "
            "models like all-MiniLM-L6-v2 produce 384-dimensional embeddings balancing quality and speed. "
            "Cosine similarity is commonly used to measure semantic similarity between embeddings. "
            "FAISS IndexFlatIP with L2-normalized vectors computes cosine similarity efficiently. "
            "For production use at scale, approximate nearest neighbor indices like HNSW provide "
            "sub-linear query time with minimal accuracy loss. Metadata filtering (filtering by document "
            "type, date, or source) is a critical feature of production vector databases."
        ),
    },
    {
        "doc_id": "cicd_ml",
        "title": "CI/CD for Machine Learning",
        "text": (
            "Continuous Integration and Continuous Delivery (CI/CD) for machine learning extends "
            "traditional software CI/CD to handle the unique challenges of ML systems. ML CI/CD pipelines "
            "must test not only code but also data quality, model performance, and infrastructure. "
            "Key stages in ML CI/CD include: data validation (schema checks, distribution tests), "
            "model training (triggered by data or code changes), model evaluation (comparison against "
            "a baseline or champion model), model registration (storing approved models in a registry), "
            "and model deployment (staging then production rollout). Tools commonly used include "
            "GitHub Actions, GitLab CI, Jenkins, and dedicated ML platforms like SageMaker Pipelines "
            "and Vertex AI Pipelines. Model testing includes unit tests for preprocessing functions, "
            "integration tests for the full training pipeline, and performance tests with held-out "
            "validation sets. Shadow deployments and canary releases are CI/CD deployment strategies "
            "that reduce risk. Model cards and documentation should be automatically generated and "
            "published as part of the CI/CD process. Versioning of data, code, and models must be "
            "synchronized to ensure reproducibility."
        ),
    },
]

# Evaluation Queries with Ground-Truth Relevant Document IDs
EVAL_QUERIES = [
    {
        "query_id": "q1",
        "question": "What is MLOps and what are its core goals?",
        "relevant": {"mlops_intro"},
    },
    {
        "query_id": "q2",
        "question": "How do feature stores prevent training-serving skew?",
        "relevant": {"feature_engineering"},
    },
    {
        "query_id": "q3",
        "question": "What deployment strategies are used to minimize risk when releasing a new model?",
        "relevant": {"deployment_serving"},
    },
    {
        "query_id": "q4",
        "question": "How does RAG reduce hallucination in large language models?",
        "relevant": {"rag_overview"},
    },
    {
        "query_id": "q5",
        "question": "What statistical tests are used to detect data drift in production ML systems?",
        "relevant": {"monitoring_drift"},
    },
    {
        "query_id": "q6",
        "question": "What are the key stages in a CI/CD pipeline for machine learning?",
        "relevant": {"cicd_ml"},
    },
    {
        "query_id": "q7",
        "question": "How does FAISS compute cosine similarity between embeddings?",
        "relevant": {"vector_databases"},
    },
    {
        "query_id": "q8",
        "question": "What tools are used for experiment tracking and hyperparameter optimization in training pipelines?",
        "relevant": {"model_training"},
    },
    {
        "query_id": "q9",
        "question": "How do chunking strategies affect retrieval quality in RAG systems?",
        "relevant": {"rag_overview", "vector_databases"},
    },
    {
        "query_id": "q10",
        "question": "What is the optimal learning rate for training GPT-4 on a custom dataset?",
        "relevant": set(),  # out-of-scope: not covered in the corpus
    },
]


# Text Chunker
class TextChunker:
    """Recursive character text splitter with configurable separators."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        separators: Optional[List[str]] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def _split(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using the separator hierarchy."""
        if not text:
            return []

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep:
            parts = text.split(sep)
        else:
            parts = list(text)

        chunks: List[str] = []
        current = ""

        for part in parts:
            segment = (current + sep + part).strip() if current else part.strip()

            if len(segment) <= self.chunk_size:
                current = segment
            else:
                # Current buffer is full — flush it
                if current:
                    chunks.append(current)
                # Try to split the oversized part further
                if len(part) > self.chunk_size and remaining_seps:
                    sub_chunks = self._split(part, remaining_seps)
                    chunks.extend(sub_chunks[:-1])
                    current = sub_chunks[-1] if sub_chunks else ""
                else:
                    current = part

        if current:
            chunks.append(current)

        # Apply overlap: each chunk starts with the tail of the previous chunk
        if self.chunk_overlap > 0 and len(chunks) > 1:
            overlapped: List[str] = [chunks[0]]
            for i in range(1, len(chunks)):
                tail = chunks[i - 1][-self.chunk_overlap:]
                overlapped.append(tail + " " + chunks[i])
            return overlapped

        return chunks

    def chunk_documents(self, docs: List[Dict]) -> List[Dict]:
        """Split a list of documents into chunks with metadata."""
        all_chunks: List[Dict] = []
        for doc in docs:
            raw_chunks = self._split(doc["text"], self.separators)
            for idx, chunk_text in enumerate(raw_chunks):
                all_chunks.append(
                    {
                        "chunk_id": f"{doc['doc_id']}_chunk_{idx}",
                        "doc_id": doc["doc_id"],
                        "title": doc.get("title", ""),
                        "text": chunk_text,
                        "chunk_index": idx,
                    }
                )
        return all_chunks


# Ollama Integration
def ollama_generate(
    prompt: str,
    base_url: str = OLLAMA_BASE_URL,
    model: str = OLLAMA_MODEL,
    timeout: int = 120,
) -> str:
    """Call Ollama's /api/generate endpoint and return the full response text."""
    url = f"{base_url}/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        return "[ERROR: Ollama not running. Start with: ollama serve]"
    except requests.exceptions.Timeout:
        return "[ERROR: Ollama request timed out]"
    except Exception as exc:
        return f"[ERROR: {exc}]"


# RAG Pipeline
class RAGPipeline:
    """End-to-end RAG pipeline: index building, retrieval, and grounded generation."""

    def __init__(
        self,
        embed_model_name: str = EMBED_MODEL_NAME,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        ollama_base_url: str = OLLAMA_BASE_URL,
        ollama_model: str = OLLAMA_MODEL,
    ):
        self.embed_model_name = embed_model_name
        self.ollama_base_url = ollama_base_url
        self.ollama_model = ollama_model

        print(f"Loading embedding model: {embed_model_name}")
        self.embed_model = SentenceTransformer(embed_model_name)
        self._embed_dim = self.embed_model.get_sentence_embedding_dimension()

        self.chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.chunks: List[Dict] = []
        self.index: Optional[faiss.IndexFlatIP] = None

    def build_index(self, docs: List[Dict]) -> None:
        """Chunk documents, embed, and build the FAISS index."""
        print(f"Chunking {len(docs)} documents...")
        self.chunks = self.chunker.chunk_documents(docs)
        print(f"  → {len(self.chunks)} chunks created")

        texts = [c["text"] for c in self.chunks]
        print(f"Encoding {len(texts)} chunks with {self.embed_model_name}...")
        embeddings = self.embed_model.encode(
            texts, convert_to_numpy=True, batch_size=32, show_progress_bar=False
        ).astype(np.float32)

        # L2-normalize so IndexFlatIP computes cosine similarity
        faiss.normalize_L2(embeddings)

        self.index = faiss.IndexFlatIP(self._embed_dim)
        self.index.add(embeddings)
        print(f"  → FAISS index built ({self.index.ntotal} vectors, dim={self._embed_dim})")

    def retrieve(self, query: str, k: int = DEFAULT_TOP_K) -> List[Dict]:
        """Retrieve the top-k most relevant chunks for a query."""
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        q_emb = self.embed_model.encode([query], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(q_emb)

        k_actual = min(k, len(self.chunks))
        scores, indices = self.index.search(q_emb, k_actual)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                chunk = dict(self.chunks[idx])
                chunk["score"] = float(score)
                results.append(chunk)
        return results

    def generate(self, query: str, retrieved: List[Dict]) -> str:
        """Generate a grounded answer using retrieved context."""
        if not retrieved:
            context_str = "No relevant context found in the knowledge base."
        else:
            context_parts = []
            for i, chunk in enumerate(retrieved, 1):
                context_parts.append(
                    f"[{i}] (Source: {chunk['title']})\n{chunk['text']}"
                )
            context_str = "\n\n".join(context_parts)

        prompt = (
            "You are a knowledgeable MLOps assistant. Answer the question using ONLY the "
            "provided context. If the context does not contain enough information to answer "
            "the question, say so clearly.\n\n"
            f"Context:\n{context_str}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )
        return ollama_generate(prompt, base_url=self.ollama_base_url, model=self.ollama_model)

    def query(self, question: str, k: int = DEFAULT_TOP_K) -> Dict[str, Any]:
        """Run the full RAG pipeline and return results with latency breakdown."""
        t0 = time.perf_counter()
        retrieved = self.retrieve(question, k=k)
        t_retrieve = time.perf_counter()

        answer = self.generate(question, retrieved)
        t_generate = time.perf_counter()

        return {
            "question": question,
            "answer": answer,
            "retrieved_chunks": retrieved,
            "latency": {
                "retrieval_ms": round((t_retrieve - t0) * 1000, 2),
                "generation_ms": round((t_generate - t_retrieve) * 1000, 2),
                "total_ms": round((t_generate - t0) * 1000, 2),
            },
        }


# Evaluation Metrics
def precision_at_k(retrieved_doc_ids: List[str], relevant_doc_ids: set, k: int) -> float:
    """Fraction of top-k retrieved docs that are relevant."""
    if k == 0:
        return 0.0
    top_k = retrieved_doc_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_doc_ids)
    return hits / k


def recall_at_k(retrieved_doc_ids: List[str], relevant_doc_ids: set, k: int) -> float:
    """Fraction of relevant docs found in the top-k retrieved docs (deduped by doc_id)."""
    if not relevant_doc_ids:
        return 0.0
    top_k_unique = set(retrieved_doc_ids[:k])
    hits = sum(1 for doc_id in top_k_unique if doc_id in relevant_doc_ids)
    return hits / len(relevant_doc_ids)


def reciprocal_rank(retrieved_doc_ids: List[str], relevant_doc_ids: set) -> float:
    """Reciprocal of the rank of the first relevant document."""
    for rank, doc_id in enumerate(retrieved_doc_ids, 1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def run_evaluation(
    pipeline: RAGPipeline,
    queries: List[Dict],
    k: int = DEFAULT_TOP_K,
) -> Dict[str, Any]:
    """Evaluate the pipeline on a set of queries and return per-query and aggregate metrics."""
    results = []
    for q in queries:
        question = q["question"]
        relevant = q["relevant"]
        query_id = q["query_id"]

        result = pipeline.query(question, k=k)
        retrieved = result["retrieved_chunks"]
        retrieved_doc_ids = [c["doc_id"] for c in retrieved]

        p_k = precision_at_k(retrieved_doc_ids, relevant, k)
        r_k = recall_at_k(retrieved_doc_ids, relevant, k)
        rr = reciprocal_rank(retrieved_doc_ids, relevant)

        results.append(
            {
                "query_id": query_id,
                "question": question,
                "relevant_doc_ids": list(relevant),
                "retrieved_doc_ids": retrieved_doc_ids,
                "precision_at_k": round(p_k, 4),
                "recall_at_k": round(r_k, 4),
                "mrr": round(rr, 4),
                "retrieval_ms": result["latency"]["retrieval_ms"],
                "generation_ms": result["latency"]["generation_ms"],
                "total_ms": result["latency"]["total_ms"],
                "answer": result["answer"],
            }
        )
        print(
            f"  [{query_id}] P@{k}={p_k:.3f}  R@{k}={r_k:.3f}  RR={rr:.3f}  "
            f"({result['latency']['retrieval_ms']:.0f}ms retrieve, "
            f"{result['latency']['generation_ms']:.0f}ms generate)"
        )

    # Compute aggregates (exclude out-of-scope queries from P/R/MRR averages)
    in_scope = [r for r in results if r["relevant_doc_ids"]]
    avg_precision = np.mean([r["precision_at_k"] for r in in_scope]) if in_scope else 0.0
    avg_recall = np.mean([r["recall_at_k"] for r in in_scope]) if in_scope else 0.0
    avg_mrr = np.mean([r["mrr"] for r in in_scope]) if in_scope else 0.0
    avg_retrieval_ms = np.mean([r["retrieval_ms"] for r in results])
    avg_generation_ms = np.mean([r["generation_ms"] for r in results])

    return {
        "per_query": results,
        "aggregate": {
            "avg_precision_at_k": round(float(avg_precision), 4),
            "avg_recall_at_k": round(float(avg_recall), 4),
            "avg_mrr": round(float(avg_mrr), 4),
            "avg_retrieval_ms": round(float(avg_retrieval_ms), 2),
            "avg_generation_ms": round(float(avg_generation_ms), 2),
            "n_queries": len(results),
            "n_in_scope": len(in_scope),
            "k": k,
        },
    }


# Chunk-Size Comparison Experiment
def compare_chunk_sizes(
    docs: List[Dict],
    eval_queries: List[Dict],
    chunk_configs: Optional[List[Dict]] = None,
) -> Dict[str, Any]:
    """Compare RAG performance across different chunk sizes."""
    if chunk_configs is None:
        chunk_configs = [
            {"chunk_size": 256, "chunk_overlap": 32},
            {"chunk_size": 512, "chunk_overlap": 64},
            {"chunk_size": 1024, "chunk_overlap": 128},
        ]

    comparison_results = {}
    for cfg in chunk_configs:
        size = cfg["chunk_size"]
        overlap = cfg["chunk_overlap"]
        label = f"chunk_{size}"
        print(f"\n--- Evaluating chunk_size={size}, chunk_overlap={overlap} ---")

        pipeline = RAGPipeline(chunk_size=size, chunk_overlap=overlap)
        pipeline.build_index(docs)
        eval_results = run_evaluation(pipeline, eval_queries)

        comparison_results[label] = {
            "config": cfg,
            "n_chunks": len(pipeline.chunks),
            "aggregate": eval_results["aggregate"],
        }

    return comparison_results


# Main — Run full evaluation and save results
if __name__ == "__main__":
    print("=" * 70)
    print("Milestone 6 — Part 1: RAG Pipeline Evaluation")
    print("=" * 70)

    # Build primary pipeline with default settings
    pipeline = RAGPipeline()
    pipeline.build_index(DOCUMENTS)

    print("\nRunning evaluation on 10 queries...")
    eval_results = run_evaluation(pipeline, EVAL_QUERIES)

    agg = eval_results["aggregate"]
    print(f"\nAggregate Results (k={agg['k']}, n_in_scope={agg['n_in_scope']}):")
    print(f"  Avg Precision@{agg['k']}: {agg['avg_precision_at_k']:.4f}")
    print(f"  Avg Recall@{agg['k']}:    {agg['avg_recall_at_k']:.4f}")
    print(f"  Avg MRR:               {agg['avg_mrr']:.4f}")
    print(f"  Avg Retrieval Latency: {agg['avg_retrieval_ms']:.1f} ms")
    print(f"  Avg Generation Latency:{agg['avg_generation_ms']:.1f} ms")

    # Chunk-size comparison
    print("\n" + "=" * 70)
    print("Chunk-Size Comparison Experiment")
    print("=" * 70)
    comparison = compare_chunk_sizes(DOCUMENTS, EVAL_QUERIES)

    print("\nChunk-Size Comparison Summary:")
    for label, res in comparison.items():
        a = res["aggregate"]
        print(
            f"  {label}: n_chunks={res['n_chunks']}  "
            f"P@{a['k']}={a['avg_precision_at_k']:.3f}  "
            f"R@{a['k']}={a['avg_recall_at_k']:.3f}  "
            f"MRR={a['avg_mrr']:.3f}"
        )

    # Save all results
    output = {
        "evaluation": eval_results,
        "chunk_size_comparison": comparison,
    }
    with open("rag_eval_results.json", "w") as f:
        json.dump(output, f, indent=2, default=list)
    print("\nResults saved to rag_eval_results.json")
