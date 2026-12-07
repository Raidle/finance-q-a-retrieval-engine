# finance q&a retrieval engine (CS410)

A search engine over community answers to personal-finance questions from the FiQA-2018 dataset. It compares three ranking methods from the course: BM25, query likelihood with Dirichlet smoothing, and BM25 + RM3. They are evaluated with MAP and nDCG@10.

## why we implemented the ranking ourselves (no Pyserini)

Libraries like Pyserini (built on Lucene) already provide BM25, query likelihood, and RM3. We chose to write the index and the rankers from scratch instead:

- **Smaller, simpler install.** The project needs only `ir_datasets` and plain Python. Pyserini needs Java 21 and a large set of dependencies (about 2 GB, including PyTorch), which makes the project harder to set up and run.
- **Full control over the code.** We can change the tokenizer, the index, and the scoring formulas directly. For example, RM3 needs BM25 to accept weighted query terms (`search_weighted`), which we added in a few lines. We aren't limited to what a library exposes.
- **Learning.** We wanted to understand how BM25, query likelihood, and RM3 actually work by implementing them, then compare them on the same index and the same preprocessing.

As a check that our version is correct, our BM25 scores nDCG@10 = 0.229 on the FiQA test set with default parameters. The published BEIR baseline, which uses Lucene's BM25, scores 0.236.

## setup

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.9 or newer works.

## data

We use the BEIR version of FiQA through the `ir_datasets` package. The first time you load it, the dataset (~17 MB zip) downloads into `~/.ir_datasets/`. That's outside the repo, so it never gets committed.

To check that loading works:
```
python -m src.data
```

### what's in it (checked against the real data)

| | fields | size |
|---|---|---|
| docs (answers) | `doc_id` (str), `text` (str) | 57,638 (no title field) |
| queries | `query_id` (str), `text` (str) | dev: 500, test: 648 |
| qrels | `query_id`, `doc_id`, `relevance` (int) | dev: 1,238, test: 1,706 |

- **Relevance is always 1**, so the judgments are binary. A doc is either judged relevant or not judged at all, and unjudged docs count as non-relevant.
- Every dev and test query has at least one relevant doc.
- IDs are strings (e.g. `'31'`), not ints. Keep them as strings everywhere.

### splits

- **dev:** use for tuning parameters (k1, b, mu, RM3 settings)
- **test:** use **only** for the final reported numbers. Never tune on it.
- **train** also exists, but we don't need it (no learned ranking).

### loaders (`src/data.py`)

```python
from src.data import load_docs, load_queries, load_qrels

docs = load_docs()              # dict: doc_id -> text
queries = load_queries("dev")   # dict: query_id -> question text
qrels = load_qrels("dev")       # dict: query_id -> {doc_id: relevance}
```

`load_qrels` only lists the relevant docs. Check relevance with `doc_id in qrels[query_id]`.

## preprocessing (`src/preprocess.py`)

```python
from src.preprocess import tokenize
tokenize("Should I pay off student loans or invest?")   # ['pay', 'student', 'loans', 'invest']
```

**Docs and queries must both go through `tokenize()`.** If they were processed differently, query terms wouldn't match the index.

Steps:
1. **Lowercase.**
2. **Split on anything that isn't a letter or digit.** Punctuation and symbols act as separators. Digits are kept because numbers matter in finance ("401k", "2018", "529"). Side effect: "401(k)" becomes `401`, `k`, and "$1,000" becomes `1`, `000`. Queries get split the same way, so they still match.
3. **Remove stopwords.** We use the standard English list (the same words as NLTK's), copied into the file so nothing extra needs installing. It also drops leftover pieces like `s` and `t` from "company's" and "don't".
4. **No stemming** (team decision). "loan" and "loans" are separate terms. We may revisit this if dev results suggest it would help.

Stats over the whole collection after tokenizing:

| | |
|---|---|
| total tokens | 4,088,297 |
| average doc length | 70.9 tokens |
| vocabulary size | 75,199 terms |
| empty docs | 40 (38 have empty text in the dataset, 2 are all stopwords) |
| time to tokenize all docs | ~2 s |

Empty docs stay in the index with length 0. They can never match a query, so they never show up in results.

## inverted index (`src/index.py`)

Build it once (about 5 s, writes `data/index.pkl`, ~31 MB, gitignored):
```
python -m src.index
```

Then, in any code:
```python
from src.index import load_index
index = load_index()   # about 1 s
```

`load_index()` returns a plain dict:

| key | type | meaning |
|---|---|---|
| `postings` | `{term: [(doc_id, tf), ...]}` | every doc containing the term, with its count in that doc |
| `df` | `{term: int}` | number of docs containing the term |
| `cf` | `{term: int}` | total count of the term across the collection |
| `doc_lengths` | `{doc_id: int}` | doc length in tokens (after `tokenize`) |
| `avg_doc_length` | `float` | 70.9 |
| `num_docs` | `int` | 57,638 |
| `total_tokens` | `int` | 4,088,297 (sum of doc lengths) |

The vocabulary has 75,199 terms. A term that isn't in `postings` appears in no doc, so check with `term in index["postings"]` before looking it up. For QL, `p(w|C) = index["cf"][w] / index["total_tokens"]`.

Postings follow the order of the docs in the dataset. They are not sorted by doc_id, which our term-at-a-time scoring doesn't need.

## BM25 (`src/bm25.py`)

```python
from src.bm25 import search, search_weighted
search("should I pay off student loans or invest?", k=10)        # [(doc_id, score), ...] best first
search_weighted({"student": 1.0, "loans": 1.0, "invest": 0.5}, k=10)  # weighted query, for RM3
```

- Standard Okapi BM25 with `k1=1.2` and `b=0.75` by default. Both functions take `k1` and `b` as arguments for tuning.
- **IDF** uses `log(1 + (N - df + 0.5) / (df + 0.5))`, Lucene's version. The `1 +` keeps it positive for very common terms, which the classic formula doesn't. It also makes our scores comparable to Pyserini's.
- **Term-at-a-time scoring:** only docs in some query term's postings list get a score.
- `search_weighted` keys must already be tokenized terms. `search(query)` tokenizes the query and gives each term a weight equal to its count, so the two functions give identical results when all weights are 1 (checked).
- Ties are broken by doc_id, so runs are repeatable.
- The index loads once, on the first search, and is reused after that.

To run every query in a split and write a run file (500 dev queries take about 6 s):
```
python -m scripts.run_bm25 --split dev                       # -> runs/bm25_dev.txt
python -m scripts.run_bm25 --split dev --k1 0.9 --b 0.4      # try other parameters
```

Sanity check with default parameters (computed quickly, not the team's eval script): dev nDCG@10 = 0.232, test nDCG@10 = 0.229. The published BEIR BM25 baseline on FiQA test is 0.236, so we're in the expected range.

## run files (`src/run_io.py`)

```python
from src.run_io import write_run, read_run
write_run(run, "runs/bm25_dev.txt", "bm25")   # run = {query_id: [(doc_id, score), ...]} best first
run = read_run("runs/bm25_dev.txt")           # same dict back, sorted best first
```

On disk this is TREC run format, one line per result: `query_id Q0 doc_id rank score run_name`. The `runs/` folder is gitignored.

## tuning BM25 (`scripts/tune_bm25.py`)

```
python -m scripts.tune_bm25                  # pick the best setting by nDCG@10
python -m scripts.tune_bm25 --metric map     # or by MAP
```

This grid-searches k1 ∈ {0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1} × b ∈ {0.3, 0.45, 0.6, 0.75, 0.9} (35 settings, about 3.5 min) on **dev only**. The split is fixed in the code so test can't be tuned on by accident. Every setting is saved to `runs/tune_bm25_dev.csv`, and the script prints the best one plus the command for the final test run.

It needs `evaluate_run(run, qrels)` from `src/evaluate.py`, which returns a dict like `{"map": ..., "ndcg@10": ...}` averaged over queries.

**Results** (dev, with `src/evaluate.py`):
- Best by nDCG@10: **k1=0.6, b=0.45 → 0.241**, compared with 0.232 for the defaults (k1=1.2, b=0.75).
- The top settings form a flat plateau (k1 0.6–0.9, b 0.3–0.6, all within 0.001), so the exact choice barely matters.
- FiQA prefers a lower k1 (repeated terms count for less) and a lower b (less penalty for long answers) than the textbook defaults.

## evaluation (`src/evaluate.py`, `scripts/run_eval.py`)

```python
from src.evaluate import evaluate_run
evaluate_run(run, qrels)   # {"map": ..., "ndcg@10": ...}, averaged over every query in qrels
```

- `run` is `{query_id: [(doc_id, score), ...]}` best first (what `read_run` returns), and `qrels` is what `load_qrels` returns.
- Relevance is binary, so every relevant doc has gain 1 in nDCG@10. A doc not in the qrels counts as non-relevant.
- **AP** divides by the number of relevant docs for the query, so relevant docs that were never retrieved pull it down.
- The average is over every query in qrels, not just the ones in the run. A query with no results (for example, all its words are stopwords or unknown) scores 0 instead of being skipped, which would inflate the numbers.

To compare the methods, make the run files first, then:
```
python -m scripts.run_eval --split dev                    # reads runs/bm25_dev.txt, runs/ql_dev.txt, runs/rm3_dev.txt
python -m scripts.run_eval --split dev --runs runs/a.txt runs/b.txt   # or any run files
```

It prints one row per run file and one column per metric. Missing run files are skipped with a message. Use `--split test` only for the final numbers, after tuning on dev.

## final results

Each method uses its best settings from tuning on dev. Test was run once, after tuning.

| method | settings | test MAP | test nDCG@10 | dev MAP | dev nDCG@10 |
|---|---|---|---|---|---|
| **BM25** | k1=0.6, b=0.45 | **0.1933** | **0.2378** | 0.2004 | 0.2412 |
| QL-Dirichlet | mu=250 | 0.1856 | 0.2294 | 0.1978 | 0.2383 |
| BM25 + RM3 | fb_docs=10, fb_terms=20, orig_weight=0.7, BM25 k1=0.6, b=0.45 | 0.1772 | 0.2272 | 0.1973 | 0.2356 |

Test has 648 queries and dev has 500. MAP is over the top 100 results per query.

- BM25 is best on both splits, and the order (BM25 > QL > RM3) is the same on dev and test.
- Tuned BM25 slightly beats the published BEIR BM25 baseline for FiQA (test nDCG@10 0.236). With the default settings (k1=1.2, b=0.75) it scored 0.229.
- RM3 doesn't help here. FiQA answers are short and opinion-heavy, so the top feedback docs add noisy terms. The best RM3 setting also kept the most weight on the original query (0.7).

To reproduce:
```
python -m scripts.run_bm25 --split test --k1 0.6 --b 0.45
python -m scripts.run_ql   --split test --mu 250
python -m scripts.run_rm3  --split test --fb-docs 10 --fb-terms 20 --orig-weight 0.7 --k1 0.6 --b 0.45
python -m scripts.run_eval --split test
```

## search UI (`app.py`)

```
python -m src.index      # once, if data/index.pkl doesn't exist yet
streamlit run app.py     # opens http://localhost:8501
```

Type a question, pick BM25, QL-Dirichlet or BM25 + RM3, and the page shows the top 10 answers with their scores. Long answers show a preview, with the full text under "full answer".

- Each method uses its best settings from tuning on dev: BM25 k1=0.6, b=0.45; QL mu=250; RM3 fb_docs=10, fb_terms=20, orig_weight=0.7 on top of the tuned BM25. If the team settles on different final settings, change them at the top of `app.py`.
- Answers are loaded once and reused. The first search with each method also loads the index, so it takes a few seconds. Later searches are fast.
