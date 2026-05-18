# Adaptive RAG Retrieval System

![Architecture](docs/Architecture diagram.png)

An intelligent Retrieval-Augmented Generation (RAG) system that dynamically adapts retrieval strategies based on query complexity.

The system combines:

- Dense Vector Retrieval
- BM25 Sparse Retrieval
- Hybrid Retrieval
- Adaptive Query Routing
- Cross-Encoder Reranking
- FAISS Vector Search
- Retrieval Performance Tracking

Built using Python, FAISS, Sentence Transformers, BM25, and Streamlit.

---

# System Features

## Adaptive Query Routing

The system analyzes incoming queries and dynamically selects the retrieval strategy:

| Query Type | Retrieval Strategy |
|---|---|
| Simple Queries | Dense Vector Retrieval |
| Technical Queries | Hybrid Retrieval |
| Complex Queries | Hybrid Retrieval + Larger Top-K |

This improves:
- retrieval relevance
- retrieval efficiency
- semantic understanding

---

## Dense Vector Retrieval

Uses Sentence Transformers embeddings with FAISS indexing for semantic similarity search.

Embedding model:
```python
all-MiniLM-L6-v2
```

Benefits:
- semantic understanding
- fast vector search
- scalable retrieval

---

## BM25 Sparse Retrieval

Implements keyword-based retrieval using BM25 ranking.

Benefits:
- exact keyword matching
- strong lexical retrieval
- improved technical document search

---

## Hybrid Retrieval

Combines:
- dense vector retrieval
- BM25 retrieval

using Reciprocal Rank Fusion (RRF).

Benefits:
- improved retrieval robustness
- better semantic + lexical matching
- reduced retrieval noise

---

## Cross-Encoder Reranking

Applies semantic reranking after retrieval using a cross-encoder model.

Benefits:
- improves final ranking quality
- suppresses irrelevant chunks
- improves semantic relevance

---

## Retrieval Performance Tracking

Tracks:
- retrieval latency
- reranking latency
- total query latency

This enables:
- benchmarking
- optimization
- performance analysis

---

# Architecture

```text
User Query
    ↓
Query Analyzer
    ↓
Adaptive Routing
    ↓
Dense Retrieval / Hybrid Retrieval
    ↓
RRF Fusion
    ↓
Cross-Encoder Reranking
    ↓
Final Ranked Results
```

---

# Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Vector Search | FAISS |
| Embeddings | Sentence Transformers |
| Sparse Retrieval | BM25 |
| Reranking | Cross-Encoder |
| UI | Streamlit |
| Data Processing | NumPy / Joblib |

---

# Project Structure

```text
adaptive-rag-system/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── cache/
│
├── docs/
│
├── notebooks/
│
├── src/
│   ├── adaptive/
│   ├── embeddings/
│   ├── evaluation/
│   ├── indexing/
│   ├── ingestion/
│   ├── retrieval/
│   └── ui/
│
├── tests/
│
├── requirements.txt
├── README.md
└── run.py
```

---

# Installation

## Clone Repository

```bash
git clone <repository-url>
cd adaptive-rag-system
```

---

## Create Virtual Environment

### Windows (Git Bash)

```bash
python -m venv venv
source venv/Scripts/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Running the System

## Terminal Retrieval System

```bash
python run.py
```

---

## Streamlit UI

```bash
streamlit run src/ui/app.py
```

---

# Example Queries

```text
What is FAISS?
```

```text
Compare BM25 and dense retrieval
```

```text
How does reranking improve retrieval quality?
```

```text
Explain IVFPQ indexing
```

---

# Performance Metrics

The system tracks:

- retrieval time
- rerank time
- total query latency

Example:

```text
Retrieval Time : 0.2919 sec
Rerank Time    : 0.3769 sec
Total Time     : 0.6731 sec
```

---

# Current Capabilities

- Adaptive retrieval routing
- Semantic vector search
- BM25 retrieval
- Hybrid retrieval
- Reciprocal Rank Fusion
- Cross-encoder reranking
- Retrieval benchmarking
- Interactive Streamlit UI
- Persistent caching

---

# Future Improvements

Potential improvements:

- LLM answer generation
- Conversational memory
- Query rewriting
- Multi-query retrieval
- Metadata filtering
- Evaluation datasets
- Docker deployment
- API support

---

# License

This project is intended for educational and assignment purposes.