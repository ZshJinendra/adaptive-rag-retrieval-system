class QueryAnalyzer:

    def __init__(self):

        self.complex_keywords = {
            "compare",
            "difference",
            "advantages",
            "disadvantages",
            "architecture",
            "workflow",
            "pipeline",
            "retrieval",
            "embedding",
            "semantic"
        }

        self.technical_keywords = {
            "bm25",
            "ivfpq",
            "hnsw",
            "faiss",
            "reranking",
            "dense retrieval",
            "sparse retrieval",
            "vector database"
        }

    def analyze(self, query):

        query_lower = query.lower()

        word_count = len(query_lower.split())

        complexity_score = 0

        if word_count > 8:
            complexity_score += 1

        keyword_matches = sum(
            keyword in query_lower
            for keyword in self.complex_keywords
        )

        complexity_score += keyword_matches

        has_technical_terms = any(
            keyword in query_lower
            for keyword in self.technical_keywords
        )

        if has_technical_terms:

            return {
                "complexity": "technical",
                "top_k": 5,
                "strategy": "hybrid"
            }

        if complexity_score <= 1:

            return {
                "complexity": "simple",
                "top_k": 3,
                "strategy": "vector"
            }

        elif complexity_score <= 3:

            return {
                "complexity": "medium",
                "top_k": 5,
                "strategy": "hybrid"
            }

        else:

            return {
                "complexity": "complex",
                "top_k": 8,
                "strategy": "hybrid"
            }