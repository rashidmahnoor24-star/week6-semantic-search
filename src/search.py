"""
Week 6 - Modern AI Models / Semantic Search
Stage 3: given a natural-language query, embed it with the same backend
used for the posts (see embedder.py), then rank every post by cosine
similarity to return the most semantically related posts -- even if they
don't share any exact keywords with the query.

Usage:
    python src/search.py --query "update broke game" --top_k 5
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from embedder import get_embedder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POSTS_PATH = PROJECT_ROOT / "data" / "processed" / "posts.csv"
EMBEDDINGS_PATH = PROJECT_ROOT / "embeddings" / "post_embeddings.npy"
POST_IDS_PATH = PROJECT_ROOT / "embeddings" / "post_ids.npy"
BACKEND_PATH = PROJECT_ROOT / "embeddings" / "backend.txt"


def search(query: str, top_k: int = 5, posts_path=POSTS_PATH,
           embeddings_path=EMBEDDINGS_PATH, post_ids_path=POST_IDS_PATH) -> pd.DataFrame:
    if not embeddings_path.exists():
        raise FileNotFoundError(
            "No embeddings found. Run 'python src/build_dataset.py' then "
            "'python src/embed_posts.py' first."
        )

    posts = pd.read_csv(posts_path).set_index("post_id")
    embeddings = np.load(embeddings_path)          # [num_posts, dim], unit vectors
    post_ids = np.load(post_ids_path)               # aligns each embedding row to a post_id

    # Use the SAME backend that produced the stored embeddings, so the query
    # vector lives in the same space as the post vectors.
    prefer = "auto"
    if BACKEND_PATH.exists():
        saved_backend = BACKEND_PATH.read_text().strip()
        prefer = "spacy" if saved_backend.startswith("spacy") else "hf"
    embedder, backend_name = get_embedder(prefer=prefer)

    query_vec = embedder.encode([query])[0]

    # embeddings are already L2-normalized, so cosine similarity is a plain dot product
    similarities = embeddings @ query_vec
    top_idx = np.argsort(-similarities)[:top_k]

    results = posts.loc[post_ids[top_idx]].copy()
    results["similarity"] = similarities[top_idx]
    results = results.reset_index()[["post_id", "subreddit", "title", "similarity", "url"]]
    results["similarity"] = results["similarity"].round(4)
    return results, backend_name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semantic search over the Reddit posts dataset.")
    parser.add_argument("--query", required=True, help="Natural-language search query, e.g. \"update broke game\".")
    parser.add_argument("--top_k", type=int, default=5, help="Number of related posts to return.")
    args = parser.parse_args()

    results, backend_name = search(args.query, top_k=args.top_k)
    print(f"[embedder] Using backend: {backend_name}")
    print(f"\nTop {len(results)} posts related to: \"{args.query}\"\n")
    for _, row in results.iterrows():
        print(f"[{row['similarity']:.4f}] (r/{row['subreddit']}) {row['title']}")
        print(f"          {row['url']}\n")
