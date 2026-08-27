"""
Week 6 - Modern AI Models / Semantic Search
Stage 1: build the unified posts dataset used for semantic search.

Merges two raw Reddit sources into one table of unique posts:
  data/raw/reddit_dataset.json              -> business/startups/datascience/... posts
  data/raw/reddit_posts_and_comments.csv    -> MachineLearning/health/finance/... posts

Both sources are post+comment pairs (a post repeated once per comment), so
each source is de-duplicated down to unique posts before merging.

Usage:
    python src/build_dataset.py     (run from the project root or from inside src/ -- both work)
Output:
    data/processed/posts.csv  (post_id, source, subreddit, title, body, text, url, score)
"""
import json
import re
import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_JSON_PATH = PROJECT_ROOT / "data" / "raw" / "reddit_dataset.json"
RAW_COUNTS_PATH = PROJECT_ROOT / "data" / "raw" / "reddit_data_counts.json"
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "reddit_posts_and_comments.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "posts.csv"

SUBREDDIT_RE = re.compile(r"/r/([^/]+)/")


def load_json_source(path: str, counts_path: str = RAW_COUNTS_PATH) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        posts = json.load(f)["posts"]

    # reddit_dataset.json stores posts as consecutive blocks, one block per
    # subreddit, sized exactly per reddit_data_counts.json. Some posts within
    # a subreddit are themselves links to outside articles (no /r/<name>/ in
    # their URL), so the block boundaries -- not URL parsing -- are the
    # reliable way to recover each post's subreddit.
    subreddits = ["unknown"] * len(posts)
    if os.path.exists(counts_path):
        with open(counts_path, "r", encoding="utf-8") as f:
            counts = json.load(f)
        idx = 0
        for name, n in counts.items():
            for i in range(idx, min(idx + n, len(posts))):
                subreddits[i] = name
            idx += n

    df = pd.DataFrame(posts)
    df["subreddit"] = subreddits
    df = df.rename(columns={"post_score": "score"})
    df = df.drop_duplicates(subset=["title", "body"]).reset_index(drop=True)
    df["source"] = "reddit_dataset.json"
    return df[["source", "subreddit", "title", "body", "url", "score"]]


def load_csv_source(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={
        "post_title": "title",
        "post_text": "body",
        "post_url": "url",
        "post_upvotes": "score",
    })
    df = df.drop_duplicates(subset=["title", "body", "subreddit"]).reset_index(drop=True)
    df["source"] = "reddit_posts_and_comments.csv"
    return df[["source", "subreddit", "title", "body", "url", "score"]]


def build(json_path: str = RAW_JSON_PATH, csv_path: str = RAW_CSV_PATH, output_path: str = OUTPUT_PATH) -> pd.DataFrame:
    print(f"Loading {json_path} ...")
    df_json = load_json_source(json_path)
    print(f"  -> {len(df_json)} unique posts")

    print(f"Loading {csv_path} ...")
    df_csv = load_csv_source(csv_path)
    print(f"  -> {len(df_csv)} unique posts")

    combined = pd.concat([df_json, df_csv], ignore_index=True)
    combined["title"] = combined["title"].fillna("").astype(str).str.strip()
    combined["body"] = combined["body"].fillna("").astype(str).str.strip()
    combined = combined[(combined["title"] != "") | (combined["body"] != "")].reset_index(drop=True)

    # The text actually fed to the embedding model: title + body, since a
    # semantic search over "posts" should match on the full post content,
    # not just the title.
    combined["text"] = (combined["title"] + ". " + combined["body"]).str.strip()
    combined.insert(0, "post_id", range(len(combined)))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    combined.to_csv(output_path, index=False)

    print(f"\nTotal unique posts: {len(combined)}")
    print("Posts per subreddit (top 15):")
    print(combined["subreddit"].value_counts().head(15))
    print(f"\nSaved -> {output_path}")
    return combined


if __name__ == "__main__":
    build()
