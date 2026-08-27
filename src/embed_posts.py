"""
Week 6 - Modern AI Models / Semantic Search
Stage 2: turn every post into a dense embedding vector, so semantic
(meaning-based) similarity search is possible instead of plain keyword
matching.

Primary: sentence-transformers/all-MiniLM-L6-v2 via Hugging Face
Transformers + PyTorch (see embedder.py). Automatically falls back to
offline spaCy word vectors ONLY if the Hugging Face Hub is unreachable
(e.g. a locked-down sandbox) -- on a normal machine with internet access,
the transformer model above is what actually runs.

Usage:
    python src/embed_posts.py     (run from the project root or from inside src/ -- both work)
Output:
    embeddings/post_embeddings.npy   (float32 array, shape [num_posts, dim])
    embeddings/post_ids.npy          (post_id for each row, keeps embeddings aligned to posts.csv)
    embeddings/backend.txt           (which embedding backend was actually used)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from embedder import get_embedder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POSTS_PATH = PROJECT_ROOT / "data" / "processed" / "posts.csv"
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"
BATCH_SIZE = 32


def run(posts_path=POSTS_PATH, out_dir=EMBEDDINGS_DIR, prefer: str = "auto"):
    df = pd.read_csv(posts_path)
    df["text"] = df["text"].fillna("")
    print(f"Embedding {len(df)} posts ...")

    embedder, backend_name = get_embedder(prefer=prefer)
    print(f"[embedder] Using backend: {backend_name}")

    embeddings = embedder.encode(df["text"].tolist(), batch_size=BATCH_SIZE)

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "post_embeddings.npy"), embeddings)
    np.save(os.path.join(out_dir, "post_ids.npy"), df["post_id"].to_numpy())
    with open(os.path.join(out_dir, "backend.txt"), "w") as f:
        f.write(backend_name + "\n")

    print(f"\nSaved embeddings: {embeddings.shape} -> {out_dir}/post_embeddings.npy")
    print(f"Backend used: {backend_name}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Embed all posts for semantic search.")
    parser.add_argument("--backend", choices=["auto", "hf", "spacy"], default="auto",
                         help="Force a specific embedding backend instead of auto-detecting.")
    args = parser.parse_args()
    run(prefer=args.backend)
