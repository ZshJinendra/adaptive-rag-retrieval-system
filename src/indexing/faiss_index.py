import faiss
import numpy as np


class FaissIndexer:

    def __init__(self):

        self.index = None

    def build_index(self, embeddings):

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(dimension)

        self.index.add(
            np.array(embeddings).astype("float32")
        )

    def search(self, query_embedding, top_k=5):

        distances, indices = self.index.search(
            np.array([query_embedding]).astype("float32"),
            top_k
        )

        return distances[0], indices[0]

    def save_index(self, save_path):

        faiss.write_index(self.index, save_path)

    def load_index(self, load_path):

        self.index = faiss.read_index(load_path)