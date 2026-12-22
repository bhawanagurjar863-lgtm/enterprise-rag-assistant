import faiss
import numpy as np


class VectorStore:
    def __init__(self, dimension=384):
        self.index = faiss.IndexFlatL2(dimension)
        self.documents = []

    def add_documents(self, texts, embeddings):
        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )
        self.index.add(embeddings)
        self.documents.extend(texts)

    def search(self, query_embedding, top_k=3, threshold=1.0):
        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        ).reshape(1, -1)

        distances, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for distance, index in zip(distances[0], indices[0]):
            if index != -1 and distance <= threshold:
                results.append({
                    "text": self.documents[index],
                    "distance": float(distance)
                })

        return results
