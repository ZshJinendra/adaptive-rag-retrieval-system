from rank_bm25 import BM25Okapi


class BM25Indexer:

    def __init__(self):

        self.bm25 = None
        self.tokenized_chunks = None

    def build_index(self, chunks):

        self.tokenized_chunks = [
            chunk["content"].lower().split()
            for chunk in chunks
        ]

        self.bm25 = BM25Okapi(self.tokenized_chunks)

    def search(self, query, top_k=5):

        tokenized_query = query.lower().split()

        scores = self.bm25.get_scores(tokenized_query)

        ranked_results = sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True
        )

        return ranked_results[:top_k]