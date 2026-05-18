import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))


import time
import joblib
import streamlit as st

from src.embeddings.embedder import EmbeddingModel

from src.indexing.faiss_index import FaissIndexer
from src.indexing.bm25_index import BM25Indexer

from src.retrieval.vector_retriever import VectorRetriever
from src.retrieval.keyword_retriever import KeywordRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker

from src.adaptive.query_analyzer import QueryAnalyzer


st.set_page_config(
    page_title="Adaptive RAG System",
    page_icon="🧠",
    layout="wide"
)


CACHE_DIR = "data/cache"

EMBEDDINGS_PATH = f"{CACHE_DIR}/embeddings.npy"
CHUNKS_PATH = f"{CACHE_DIR}/chunks.pkl"
FAISS_INDEX_PATH = f"{CACHE_DIR}/faiss.index"


@st.cache_resource
def load_pipeline():

    chunks = joblib.load(CHUNKS_PATH)

    indexer = FaissIndexer()
    indexer.load_index(FAISS_INDEX_PATH)

    embedder = EmbeddingModel()

    bm25_index = BM25Indexer()
    bm25_index.build_index(chunks)

    vector_retriever = VectorRetriever(
        embedder=embedder,
        indexer=indexer,
        chunks=chunks
    )

    keyword_retriever = KeywordRetriever(
        bm25_index=bm25_index,
        chunks=chunks
    )

    hybrid_retriever = HybridRetriever(
        vector_retriever=vector_retriever,
        keyword_retriever=keyword_retriever
    )

    reranker = Reranker()

    query_analyzer = QueryAnalyzer()

    return (
        vector_retriever,
        hybrid_retriever,
        reranker,
        query_analyzer,
        chunks
    )


(
    vector_retriever,
    hybrid_retriever,
    reranker,
    query_analyzer,
    chunks
) = load_pipeline()


# =========================
# SIDEBAR
# =========================

with st.sidebar:

    st.title("System Overview")

    st.markdown("---")

    st.markdown("### Retrieval Features")

    st.markdown("""
    - Dense Vector Retrieval
    - BM25 Sparse Retrieval
    - Hybrid Search
    - Adaptive Query Routing
    - Cross-Encoder Reranking
    - FAISS Vector Index
    """)

    st.markdown("---")

    st.markdown("### System Stats")

    st.metric("Loaded Chunks", len(chunks))
    st.metric("Embedding Model", "MiniLM-L6-v2")

    st.markdown("---")

    st.success("System Ready")


# =========================
# MAIN HEADER
# =========================

st.title("Adaptive RAG Retrieval System")

st.markdown("""
Production-inspired Retrieval-Augmented Generation system
with adaptive retrieval strategies and semantic reranking.
""")

st.markdown("---")


# =========================
# QUERY INPUT
# =========================

query = st.text_input(
    "Enter your query",
    placeholder="Ask something about FAISS, BM25, reranking, retrieval..."
)


# =========================
# SEARCH EXECUTION
# =========================

if query:

    with st.spinner("Running adaptive retrieval pipeline..."):

        total_start = time.time()

        analysis = query_analyzer.analyze(query)

        retrieval_start = time.time()

        if analysis["strategy"] == "vector":

            results = vector_retriever.search(
                query,
                top_k=analysis["top_k"]
            )

        else:

            results = hybrid_retriever.search(
                query,
                top_k=analysis["top_k"]
            )

        retrieval_time = round(
            time.time() - retrieval_start,
            4
        )

        rerank_start = time.time()

        reranked_results = reranker.rerank(
            query,
            results,
            top_k=analysis["top_k"]
        )

        rerank_time = round(
            time.time() - rerank_start,
            4
        )

        total_time = round(
            time.time() - total_start,
            4
        )

    # =========================
    # ADAPTIVE DECISION
    # =========================

    st.subheader("Adaptive Retrieval Decision")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Complexity",
        analysis["complexity"]
    )

    c2.metric(
        "Strategy",
        analysis["strategy"]
    )

    c3.metric(
        "Top K",
        analysis["top_k"]
    )

    st.markdown("---")

    # =========================
    # PERFORMANCE METRICS
    # =========================

    st.subheader("Performance Metrics")

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Retrieval Time",
        f"{retrieval_time} sec"
    )

    m2.metric(
        "Rerank Time",
        f"{rerank_time} sec"
    )

    m3.metric(
        "Total Time",
        f"{total_time} sec"
    )

    st.markdown("---")

    # =========================
    # RESULTS
    # =========================

    st.subheader("Retrieved Results")

    for idx, result in enumerate(reranked_results, start=1):

        with st.container():

            st.markdown(f"## Result {idx}")

            score_col1, score_col2 = st.columns(2)

            if "fusion_score" in result:

                score_col1.metric(
                    "Fusion Score",
                    f"{result['fusion_score']:.6f}"
                )

            if "rerank_score" in result:

                score_col2.metric(
                    "Rerank Score",
                    f"{result['rerank_score']:.4f}"
                )

            st.caption(result["source"])

            with st.expander(
                "View Retrieved Content",
                expanded=(idx == 1)
            ):

                st.write(result["content"][:1500])

            st.markdown("---")


# =========================
# FOOTER
# =========================

st.markdown("---")

st.caption(
    "Adaptive RAG System • FAISS + BM25 + Hybrid Retrieval + Reranking"
)