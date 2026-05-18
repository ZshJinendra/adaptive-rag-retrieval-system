import time


class RetrievalEvaluator:

    def __init__(self):

        self.metrics = []

    def start_timer(self):

        return time.time()

    def end_timer(self, start_time):

        return round(time.time() - start_time, 4)

    def log_query(
        self,
        query,
        strategy,
        top_k,
        retrieval_time,
        rerank_time,
        total_time
    ):

        self.metrics.append({
            "query": query,
            "strategy": strategy,
            "top_k": top_k,
            "retrieval_time": retrieval_time,
            "rerank_time": rerank_time,
            "total_time": total_time
        })

    def print_summary(self):

        if not self.metrics:
            return

        total_queries = len(self.metrics)

        avg_retrieval = sum(
            m["retrieval_time"]
            for m in self.metrics
        ) / total_queries

        avg_rerank = sum(
            m["rerank_time"]
            for m in self.metrics
        ) / total_queries

        avg_total = sum(
            m["total_time"]
            for m in self.metrics
        ) / total_queries

        print("\n" + "=" * 80)
        print("RETRIEVAL PERFORMANCE SUMMARY")
        print("=" * 80)

        print(f"Total Queries        : {total_queries}")
        print(f"Average Retrieval    : {avg_retrieval:.4f} sec")
        print(f"Average Reranking    : {avg_rerank:.4f} sec")
        print(f"Average Total Time   : {avg_total:.4f} sec")

        print("=" * 80)