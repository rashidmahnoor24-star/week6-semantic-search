# Week 6 — Semantic Search over Reddit Posts

Build a semantic search engine: given a natural-language query, return the
most *meaning-related* posts from a real Reddit dataset — even when the
query shares no exact words with the post (e.g. querying "update broke
game" should surface posts about a patch/release causing bugs, not just
posts containing the literal words "update" and "broke").

**Concepts:** embeddings, transformers, semantic similarity
**Libraries:** Hugging Face Transformers, PyTorch

## Project structure
```
semantic-search/
├── data/
│   ├── raw/
│   │   ├── reddit_dataset.json              # business/startups/datascience/... posts
│   │   ├── reddit_data_counts.json          # per-subreddit post counts for reddit_dataset.json
│   │   └── reddit_posts_and_comments.csv    # MachineLearning/health/finance/... posts
│   └── processed/
│       └── posts.csv                        # merged, de-duplicated posts (built by build_dataset.py)
├── embeddings/
│   ├── post_embeddings.npy                  # one vector per post (built by embed_posts.py)
│   ├── post_ids.npy                         # aligns each embedding row back to a post_id
│   └── backend.txt                          # which embedding backend produced these vectors
├── src/
│   ├── embedder.py                          # shared embedding backend (HF transformer + offline fallback)
│   ├── build_dataset.py                     # Stage 1: merge + clean the two raw sources
│   ├── embed_posts.py                       # Stage 2: embed every post
│   └── search.py                            # Stage 3: embed a query and rank posts by similarity
├── requirements.txt
└── README.md
```

## How it works
1. **`build_dataset.py`** merges the two raw Reddit sources into one table of
   **7,337 unique posts** (title + body + subreddit), since both raw sources
   are post+comment pairs (each post repeated once per comment).
2. **`embed_posts.py`** turns every post's text into an embedding vector
   (see "Embedding backend" below) and L2-normalizes each vector.
3. **`search.py`** embeds the query the same way, then ranks every post by
   **cosine similarity** (a plain dot product, since embeddings are already
   unit vectors) and returns the top-k most related posts.

This is the same idea behind real semantic search / RAG systems: instead of
matching literal keywords, posts and queries are compared in a learned
"meaning space" where semantically similar sentences end up close together.

## Embedding backend
`src/embedder.py` provides two interchangeable backends behind one interface:

| Backend | Model | When it's used |
|---|---|---|
| **Hugging Face Transformers + PyTorch** (primary) | `sentence-transformers/all-MiniLM-L6-v2` (384-dim transformer sentence embeddings) | Default, anywhere with normal internet access — downloads the model (~90MB) once from the Hugging Face Hub, then caches it locally |
| **spaCy word vectors** (offline fallback) | `en_core_web_md` (300-dim GloVe-style vectors, averaged per post) | **Only** if the Hugging Face Hub can't be reached (e.g. a locked-down sandbox/CI box with no access to huggingface.co) |

`embed_posts.py` and `search.py` both call `get_embedder()`, which tries the
Hugging Face backend first and only drops to the spaCy fallback if that
raises a connection error — it prints a clear message when this happens, and
records which backend was actually used in `embeddings/backend.txt` so
`search.py` always queries with the matching backend. **On a normal laptop
with internet access (e.g. running this in VS Code), the fallback path never
triggers — you get real transformer embeddings automatically.**

You can also force a backend explicitly:
```bash
python src/embed_posts.py --backend hf       # error out if HF Hub is unreachable, instead of silently falling back
python src/embed_posts.py --backend spacy    # force the offline fallback
```

## Setup (VS Code)
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_md   # optional: only needed for the offline fallback
```

## Run it
Works whether you run it from the project root or from inside `src/` —
every script resolves its file paths from its own location, not the
current working directory.

```bash
python src/build_dataset.py     # Stage 1 — merge raw data -> data/processed/posts.csv
python src/embed_posts.py       # Stage 2 — embed all posts -> embeddings/*.npy
python src/search.py --query "update broke game" --top_k 5
```

Example output (Hugging Face backend, on a machine with internet):
```
[embedder] Using backend: huggingface (sentence-transformers/all-MiniLM-L6-v2)

Top 5 posts related to: "update broke game"

[0.5123] (r/singularity) New patch completely broke multiplayer, unplayable now
          https://www.reddit.com/r/singularity/comments/.../
...
```
(Exact results depend on what's actually in the dataset for a given query —
semantic search returns the *closest* matches it can find, which may be
loosely related if nothing near-identical exists. This particular dataset
has very little gaming content, so a gaming-bug query mostly surfaces
tangential posts — try one of the queries below for stronger matches.)

Try other queries that match the dataset better:
```bash
python src/search.py --query "struggling to save money every month" --top_k 5
python src/search.py --query "is AI going to take over software jobs" --top_k 5
python src/search.py --query "dealing with anxiety and low motivation" --top_k 5
```

## Note on the dataset
- `reddit_dataset.json` (6,187 post+comment rows -> 5,942 unique posts) covers
  business, startups, datascience, personalfinance, changemyview,
  explainlikeimfive, singularity, CryptoCurrency, and smallbusiness. Its
  posts are stored as consecutive per-subreddit blocks (sized exactly per
  `reddit_data_counts.json`), which `build_dataset.py` uses to recover each
  post's subreddit — more reliable than parsing the URL, since some posts
  link out to external articles instead of a Reddit permalink.
- `reddit_posts_and_comments.csv` (5,708 rows -> 1,395 unique posts) covers
  MachineLearning, ADHD, addiction, cancer, depression, relationship_advice,
  and other subreddits, with an explicit `subreddit` column.
- Combined: **7,337 unique posts** used for semantic search.

## GitHub Repository
The completed project (dataset merge script, embedding pipeline with
offline fallback, search script, and data) is pushed to:

https://github.com/rashidmahnoor24-star/week6-semantic-search

To push this project there from VS Code:
```bash
cd semantic-search
git init
git add .
git commit -m "Week 6: semantic search over Reddit posts"
git branch -M main
git remote add origin https://github.com/rashidmahnoor24-star/week6-semantic-search.git
git push -u origin main
```

## Possible improvements
- Swap `all-MiniLM-L6-v2` for a larger model (e.g. `all-mpnet-base-v2`) for
  higher-quality embeddings, at the cost of slower encoding.
- Add an approximate nearest-neighbor index (e.g. FAISS) so search scales
  past a few hundred thousand posts without a full linear scan.
- Combine semantic similarity with keyword/BM25 scoring (hybrid search) for
  queries where exact terms still matter (e.g. product or version names).
- Cache query embeddings for repeated searches.
- Build a small Flask/Streamlit UI so queries can be typed instead of
  passed as a CLI argument.
