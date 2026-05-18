import os
import joblib
import numpy as np

from src.ingestion.loader import load_documents
from src.ingestion.chunker import DocumentChunker

from src.embeddings.embedder import EmbeddingModel

from src.indexing.faiss_index import FaissIndexer
from src.indexing.bm25_index import BM25Indexer

from src.retrieval.vector_retriever import VectorRetriever
from src.retrieval.keyword_retriever import KeywordRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import Reranker

from src.adaptive.query_analyzer import QueryAnalyzer

from src.evaluation.metrics import RetrievalEvaluator


CACHE_DIR = "data/cache"

EMBEDDINGS_PATH = f"{CACHE_DIR}/embeddings.npy"
CHUNKS_PATH = f"{CACHE_DIR}/chunks.pkl"
FAISS_INDEX_PATH = f"{CACHE_DIR}/faiss.index"


def generate_pipeline():

    print("\nLoading documents...")
    documents = load_documents()

    print(f"Loaded {len(documents)} documents")

    print("\nChunking documents...")
    chunker = DocumentChunker()

    chunks = chunker.chunk_documents(documents)

    print(f"Created {len(chunks)} chunks")

    texts = [chunk["content"] for chunk in chunks]

    print("\nGenerating embeddings...")
    embedder = EmbeddingModel()

    embeddings = embedder.generate_embeddings(texts)

    print(f"Embeddings shape: {embeddings.shape}")

    print("\nBuilding FAISS index...")
    indexer = FaissIndexer()

    indexer.build_index(embeddings)

    print("FAISS index built successfully!")

    print("\nSaving cache files...")

    np.save(EMBEDDINGS_PATH, embeddings)

    joblib.dump(chunks, CHUNKS_PATH)

    indexer.save_index(FAISS_INDEX_PATH)

    print("Cache saved successfully!")

    return embedder, indexer, chunks


def load_cached_pipeline():

    print("\nLoading cached files...")

    embeddings = np.load(EMBEDDINGS_PATH)

    chunks = joblib.load(CHUNKS_PATH)

    indexer = FaissIndexer()
    indexer.load_index(FAISS_INDEX_PATH)

    embedder = EmbeddingModel()

    print("Cache loaded successfully!")

    print(f"Loaded embeddings shape: {embeddings.shape}")
    print(f"Loaded chunks: {len(chunks)}")

    return embedder, indexer, chunks


def main():

    os.makedirs(CACHE_DIR, exist_ok=True)

    evaluator = RetrievalEvaluator()

    cache_exists = (
        os.path.exists(EMBEDDINGS_PATH)
        and os.path.exists(CHUNKS_PATH)
        and os.path.exists(FAISS_INDEX_PATH)
    )

    if cache_exists:

        embedder, indexer, chunks = load_cached_pipeline()

    else:

        embedder, indexer, chunks = generate_pipeline()

    print("\nBuilding BM25 index...")

    bm25_index = BM25Indexer()
    bm25_index.build_index(chunks)

    print("BM25 index built successfully!")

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

    while True:

        query = input("\nEnter query (or type 'exit'): ")

        if query.lower() == "exit":

            evaluator.print_summary()
            break

        total_start = evaluator.start_timer()

        analysis = query_analyzer.analyze(query)

        print("\nAdaptive Retrieval Decision")
        print("-" * 40)
        print(f"Complexity : {analysis['complexity']}")
        print(f"Strategy   : {analysis['strategy']}")
        print(f"Top K      : {analysis['top_k']}")

        retrieval_start = evaluator.start_timer()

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

        retrieval_time = evaluator.end_timer(retrieval_start)

        rerank_start = evaluator.start_timer()

        reranked_results = reranker.rerank(
            query,
            results,
            top_k=analysis["top_k"]
        )

        rerank_time = evaluator.end_timer(rerank_start)

        total_time = evaluator.end_timer(total_start)

        evaluator.log_query(
            query=query,
            strategy=analysis["strategy"],
            top_k=analysis["top_k"],
            retrieval_time=retrieval_time,
            rerank_time=rerank_time,
            total_time=total_time
        )

        print("\nPerformance Metrics")
        print("-" * 40)
        print(f"Retrieval Time : {retrieval_time:.4f} sec")
        print(f"Rerank Time    : {rerank_time:.4f} sec")
        print(f"Total Time     : {total_time:.4f} sec")

        print("\nTop Results:\n")

        for idx, result in enumerate(reranked_results, start=1):

            print("=" * 80)
            print(f"Result {idx}")

            if "fusion_score" in result:
                print(f"Fusion Score : {result['fusion_score']:.6f}")

            if "rerank_score" in result:
                print(f"Rerank Score : {result['rerank_score']:.4f}")

            print(f"Source        : {result['source']}")
            print()

            print(result["content"][:500])

            print("=" * 80)


if __name__ == "__main__":

    main()