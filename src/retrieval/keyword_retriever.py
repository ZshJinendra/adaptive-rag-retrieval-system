class KeywordRetriever:

    def __init__(
        self,
        bm25_index,
        chunks
    ):

        self.bm25_index = bm25_index
        self.chunks = chunks

    def search(self, query, top_k=5):

        results = self.bm25_index.search(
            query,
            top_k=top_k
        )

        formatted_results = []

        for idx, score in results:

            formatted_results.append({
                "score": float(score),
                "content": self.chunks[idx]["content"],
                "source": self.chunks[idx]["source"],
                "chunk_id": self.chunks[idx]["chunk_id"]
            })

        return formatted_results