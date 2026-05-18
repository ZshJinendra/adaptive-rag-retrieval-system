class HybridRetriever:

    def __init__(
        self,
        vector_retriever,
        keyword_retriever
    ):

        self.vector_retriever = vector_retriever
        self.keyword_retriever = keyword_retriever

    def reciprocal_rank_fusion(self, results, k=60):

        fused_scores = {}

        for result_list in results:

            for rank, result in enumerate(result_list):

                chunk_id = result["chunk_id"]

                if chunk_id not in fused_scores:

                    fused_scores[chunk_id] = {
                        **result,
                        "fusion_score": 0
                    }

                fused_scores[chunk_id]["fusion_score"] += 1 / (k + rank + 1)

        return sorted(
            fused_scores.values(),
            key=lambda x: x["fusion_score"],
            reverse=True
        )

    def search(self, query, top_k=5):

        vector_results = self.vector_retriever.search(
            query,
            top_k=top_k
        )

        keyword_results = self.keyword_retriever.search(
            query,
            top_k=top_k
        )

        fused_results = self.reciprocal_rank_fusion([
            vector_results,
            keyword_results
        ])

        return fused_results[:top_k] 