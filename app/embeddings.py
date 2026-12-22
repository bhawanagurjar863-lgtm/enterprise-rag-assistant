from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self):
        print("Loading embedding model...", flush=True)

        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        print("Embedding model loaded successfully!", flush=True)

    def generate_embeddings(self, texts):
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True
        )
        return embeddings
