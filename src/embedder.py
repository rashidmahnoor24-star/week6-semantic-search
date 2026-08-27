"""
Week 6 - Modern AI Models / Semantic Search
Shared embedding backend used by both embed_posts.py and search.py.

Primary backend: Hugging Face Transformers + PyTorch
  Model: sentence-transformers/all-MiniLM-L6-v2 (384-dim transformer
  sentence embeddings). This is what the assignment asks for, and what
  runs by default on any machine with normal internet access -- the model
  (~90MB) downloads once from the Hugging Face Hub and is cached locally
  after that.

Fallback backend: spaCy static word vectors (en_core_web_md, 300-dim GloVe-
  style vectors averaged over each post's words)
  Used automatically ONLY if the Hugging Face Hub can't be reached (e.g. a
  locked-down network/CI sandbox with no access to huggingface.co). This
  keeps the pipeline runnable everywhere, while the transformer path above
  remains the default anywhere with normal internet access -- which is the
  case for a typical laptop / VS Code setup.

Both backends expose the same interface: encode(texts) -> np.ndarray of
L2-normalized vectors, so cosine similarity is always a plain dot product.
"""
import sys

import numpy as np
import torch


class HFEmbedder:
    """Primary backend: sentence-transformers/all-MiniLM-L6-v2 via
    Hugging Face Transformers + PyTorch."""

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    MAX_LENGTH = 256

    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)
        self.model = AutoModel.from_pretrained(self.MODEL_NAME)
        self.model.eval()

    @staticmethod
    def _mean_pooling(model_output, attention_mask):
        token_embeddings = model_output.last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    def encode(self, texts, batch_size: int = 32) -> np.ndarray:
        all_embeddings = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                encoded = self.tokenizer(
                    batch, padding=True, truncation=True, max_length=self.MAX_LENGTH, return_tensors="pt",
                )
                output = self.model(**encoded)
                embeddings = self._mean_pooling(output, encoded["attention_mask"])
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                all_embeddings.append(embeddings.cpu().numpy())
        return np.vstack(all_embeddings).astype("float32")


class SpacyEmbedder:
    """Offline fallback backend: averaged spaCy word vectors
    (en_core_web_md). Used only when the Hugging Face Hub is unreachable."""

    MODEL_NAME = "en_core_web_md"

    def __init__(self):
        import spacy
        try:
            self.nlp = spacy.load(self.MODEL_NAME, disable=["ner", "parser"])
        except OSError as e:
            raise RuntimeError(
                f"Fallback embedder needs the spaCy model '{self.MODEL_NAME}'. Install it with:\n"
                f"  pip install https://github.com/explosion/spacy-models/releases/download/"
                f"{self.MODEL_NAME}-3.7.1/{self.MODEL_NAME}-3.7.1-py3-none-any.whl"
            ) from e

    def encode(self, texts, batch_size: int = 64) -> np.ndarray:
        vectors = []
        for doc in self.nlp.pipe(texts, batch_size=batch_size):
            vec = doc.vector
            norm = np.linalg.norm(vec)
            vectors.append(vec / norm if norm > 0 else vec)
        return np.vstack(vectors).astype("float32")


def get_embedder(prefer: str = "auto"):
    """Return (embedder, backend_name). 'auto' tries Hugging Face first and
    falls back to spaCy only if the Hub can't be reached -- e.g. a sandboxed
    environment with no internet access to huggingface.co. On a normal
    machine with internet, this always returns the Hugging Face backend."""
    if prefer == "spacy":
        return SpacyEmbedder(), "spacy (en_core_web_md, offline fallback)"

    if prefer in ("auto", "hf"):
        try:
            embedder = HFEmbedder()
            return embedder, f"huggingface ({HFEmbedder.MODEL_NAME})"
        except Exception as e:
            if prefer == "hf":
                raise
            print(
                f"[embedder] Could not reach the Hugging Face Hub ({e.__class__.__name__}: {e}).\n"
                f"[embedder] Falling back to offline spaCy word-vector embeddings "
                f"({SpacyEmbedder.MODEL_NAME}) so the pipeline still runs.\n"
                f"[embedder] On a machine with normal internet access this step is skipped "
                f"and the Hugging Face transformer model is used instead.",
                file=sys.stderr,
            )
            return SpacyEmbedder(), f"spacy ({SpacyEmbedder.MODEL_NAME}, offline fallback)"

    raise ValueError(f"Unknown embedder preference: {prefer}")
