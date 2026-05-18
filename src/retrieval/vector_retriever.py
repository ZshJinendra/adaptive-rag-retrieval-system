class VectorRetriever:

    def __init__(
        self,
        embedder,
        indexer,
        chunks
    ):

        self.embedder = embedder
        self.indexer = indexer
        self.chunks = chunks

    def search(self, query, top_k=5):

        query_embedding = self.embedder.generate_embeddings([query])[0]

        distances, indices = self.indexer.search(
            query_embedding,
            top_k=top_k
        )

        results = []

        for idx, distance in zip(indices, distances):

            results.append({
                "score": float(distance),
                "content": self.chunks[idx]["content"],
                "source": self.chunks[idx]["source"],
                "chunk_id": self.chunks[idx]["chunk_id"]
            })

        return results