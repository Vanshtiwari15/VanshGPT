from sentence_transformers import SentenceTransformer

class Embedder:
    """
    Text → vector encoder.
    Completely separate from GPT.
    """

    def __init__(self):
        # Small, fast, industry standard
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode(self, texts):
        """
        texts: List[str]
        returns: numpy array (N, D)
        """
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )