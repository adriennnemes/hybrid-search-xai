# Hybrid Search for Explainable AI Literature

A search and question-answering system for scientific papers on Explainable AI (XAI). It combines keyword search (BM25) with semantic search (transformer embeddings), lets you balance the two with a single parameter, and can answer questions in natural language with citations to the papers it used (RAG).

The project covers the whole pipeline: collecting papers from arXiv, indexing them, searching, answering questions, and measuring how well each retrieval method works.

## Why this project

Keyword search and semantic search fail in different ways. BM25 finds papers that contain the exact terms of a query, but misses papers that describe the same idea in other words. Embedding-based search understands meaning, but can return papers that are only loosely related to the specific question.

This project explores how these two approaches behave on XAI literature, whether combining them helps, and how the choice of embedding model affects the results. Every search result explains its own ranking, which fits the topic of the papers it searches.

## Features

- **Hybrid search** over arXiv papers: BM25, semantic search, or any mix of the two
- **Transparent ranking:** every result shows how much the keyword and the semantic part contributed to its score
- **Question answering (RAG):** answers grounded in the retrieved papers, with `[n]` citations and a list of the sources used
- **Two embedding models** compared: `all-MiniLM-L6-v2` and `all-mpnet-base-v2`
- **Reproducible evaluation** with manually labeled relevance judgments
- **Web UI** (Gradio) and a **REST API** (FastAPI), running in Docker

## How it works

```
arXiv  ->  Ingest  ->  papers.json  ->  Reindex  ->  ChromaDB (vectors) + BM25 index
                                                              |
                                          Search  <-----------+
                                            |
                                           Ask (RAG)  ->  LLM  ->  answer with citations
```

### 1. Ingestion

Paper metadata (title, abstract, authors, dates, links) is downloaded from the arXiv API for a given topic. Duplicates are removed by arXiv ID, and everything is stored in `app/data/papers.json`. The repository already contains 200 XAI papers, so you can start without downloading anything.

### 2. Indexing

Each paper's title and abstract are split into overlapping chunks. Chunk boundaries follow the embedding model's tokenizer, while the chunk text is taken directly from the original abstract, so casing, punctuation and hyphenated terms such as "post-hoc" are preserved.

Every chunk is stored twice:

- as a vector in **ChromaDB** for semantic search
- as a token list in a **BM25 index** for keyword search

A reindex always starts from a clean state, so both indexes contain exactly the same chunks.

### 3. Hybrid search

For a query, the system collects the best candidates from both semantic and keyword search. Each candidate then gets both of its real scores: its cosine similarity and its BM25 score. Both scores are normalized to the range 0 to 1 and combined:

```
score = alpha * semantic + (1 - alpha) * lexical
```

`alpha = 1.0` means pure semantic search, `alpha = 0.0` means pure BM25. Results are returned per paper: each paper appears once, represented by its best-matching chunk. The `explain` field of every result shows the raw and normalized score components.

### 4. Question answering (RAG)

`/ask` uses the same hybrid search to find the most relevant papers, then passes them to a language model as numbered sources. The model is instructed to answer only from these sources and to cite them as `[1]`, `[2]`, and so on. The response lists all sources and marks which ones were actually cited.

A source is only used if its cosine similarity to the question reaches a minimum value (`RAG_MIN_COSINE`, default 0.3). The hybrid score cannot serve this purpose: it is normalized over the candidates of each query, so the best candidate always scores high, even for a question that has nothing to do with the papers. If no paper passes the threshold, the language model is not called at all, and the system says so instead of answering from the model's own knowledge. The cosine of each source is shown in the UI, which helps to tune the threshold.

The language model is configurable: any service with an OpenAI-compatible API works, for example OpenAI, xAI (Grok), Groq, or a local model through Ollama. Since the corpus contains titles and abstracts only, the answers are limited to what the abstracts say.

## Getting started

Requirements: Docker Desktop.

```
cp .env.example .env
docker compose up --build
```

On some systems the command is `docker-compose` (with a hyphen). The first build takes a while because it installs PyTorch.

Then open:

- **Web UI:** http://localhost:8000/ui
- **API documentation:** http://localhost:8000/docs

In the UI, go to **Setup** and click **Reindex** to build the indexes from the included papers. After that, use the **Search** and **Ask (RAG)** tabs.

### Configuration

All settings have sensible defaults (see `app/core/config.py`) and can be changed in `.env`:

- **Embedding model:** `EMBEDDING_MODEL` and `CHROMA_COLLECTION`. Each model needs its own collection, because vectors of different models must not be mixed. After switching, restart the app and run a reindex. Recommended chunk sizes: 224 tokens for MiniLM, 360 for MPNet.
- **Question answering:** `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`. Without `LLM_MODEL`, search works normally and the Ask tab reports that no language model is configured.

All files the app writes (papers, BM25 index, local vector store) are kept in `app/data`. Downloaded embedding models are stored in a Docker volume, so they are only downloaded once.

For a free option, [Groq](https://console.groq.com) works well with `LLM_MODEL=openai/gpt-oss-120b`; reasoning models like this one need a higher `LLM_MAX_TOKENS` (e.g. 2000).

## API

| Endpoint | Purpose |
|---|---|
| `POST /ingest` | Download papers from arXiv for a topic |
| `POST /reindex` | Build the vector and BM25 indexes |
| `POST /search` | Hybrid search (`query`, `top_k`, `alpha`) |
| `POST /ask` | Answer a question with cited sources (`question`, `top_k`, `alpha`) |
| `GET /config` | Show the active embedding model |
| `POST /reset` | Delete the indexes (keeps the papers) |
| `POST /reset_all` | Delete the indexes and the papers |

Example:

```
POST /ask
{"question": "How are counterfactual explanations evaluated?", "top_k": 5, "alpha": 0.7}
```

## Evaluation

Search quality was measured with manually labeled data: 10 test queries (for example "post hoc explanation", "feature attribution" and "human-centered explainable ai") and 239 query–paper pairs, each labeled as relevant or not relevant. Each query was run in three modes (BM25, hybrid with `alpha = 0.7`, and semantic) with two configurations: MiniLM with 224-token chunks and MPNet with 360-token chunks.

The metric is precision: the share of relevant papers among the top 5 (P@5) and the top 10 (P@10) results.

### Results

| Configuration | Mode | P@5 | P@10 |
|---|---|---|---|
| MiniLM / 224 | BM25 | 0.70 | 0.59 |
| MiniLM / 224 | Hybrid | 0.70 | 0.56 |
| MiniLM / 224 | Semantic | 0.54 | 0.51 |
| MPNet / 360 | BM25 | 0.72 | 0.65 |
| MPNet / 360 | Hybrid | 0.70 | **0.66** |
| MPNet / 360 | Semantic | 0.66 | 0.63 |

### What the results show

- **The embedding model matters most.** MPNet is better than MiniLM in every mode, most clearly in semantic search (P@10 of 0.63 against 0.51).
- **Combining the methods does not automatically win.** With MPNet, hybrid search has the best P@10, but only slightly ahead of BM25. With MiniLM, BM25 alone is better. Pure semantic search is the weakest mode in both configurations.
- **Exact matches are not the same as relevance.** BM25 ranks "BEHAVIOR-1K: A Human-Centered, Embodied AI Benchmark", a robotics paper, highly for "human-centered explainable ai" only because it contains the exact term.
- **How a metric is computed can change the conclusion.** If several chunks of the same paper are returned, a top-10 list contains fewer than ten different papers, and dividing by that smaller number makes the list look better than it is. The system therefore returns ten different papers per query, and P@10 is always calculated over ten positions.

### Limitations

Ten queries labeled by a single person form a small benchmark, so differences of about 0.03 should be read as noise rather than as real improvements. More queries, graded relevance labels and metrics such as nDCG or MRR would make the comparison more reliable.

### Running the evaluation

With the app running:

```
python3 -m venv .venv
source .venv/bin/activate
pip install pandas requests
python evaluation/run_evaluation.py
```

The script runs all queries in all three modes, prints P@5 and P@10, and lists any papers that have not been labeled yet in `evaluation/to_label_<date>.csv`. The notebook `evaluation/retrieval_evaluation.ipynb` contains the detailed analysis.

## Tests

```
pip install -r requirements-dev.txt
pytest
```

The tests run offline. They use a small stand-in for the embedding model and a temporary vector store, so no model download is needed.

## Project structure

```
app/
  main.py            FastAPI app, mounts the UI under /ui
  routes.py          API endpoints
  schemas.py         Request and response models
  core/              Configuration and logging
  services/
    ingestion.py     arXiv download
    embeddings.py    Embedding model and chunking
    indexing.py      ChromaDB and BM25 indexes
    search.py        Hybrid search
    rag.py           Question answering
    llm.py           Language model client
  storage/           Reading and writing papers.json
  ui/                Gradio interface
  data/              Papers and indexes
evaluation/          Evaluation script, notebook, labels and results
tests/               Automated tests
```

## Technologies

- **Retrieval:** Sentence Transformers, BM25 (rank-bm25), ChromaDB
- **Question answering:** any OpenAI-compatible language model API
- **Backend and UI:** FastAPI, Gradio
- **Deployment:** Docker, Docker Compose
- **Evaluation:** Python, pandas, NumPy

## Key learnings

This project provided practical experience in information retrieval, semantic search, vector databases, embedding models, hybrid search, retrieval-augmented generation, search evaluation, and API development and deployment.

The main takeaway is that semantic and keyword retrieval solve different problems. Combining them can make search more robust, but whether it actually helps depends on the embedding model and has to be measured, not assumed. The evaluation also showed how much the details matter: how text is split into chunks, how scores are normalized, and how a metric is calculated can each change the results.

## Future improvements

- Reranking of the top results with a cross-encoder
- Query expansion
- More embedding models and a larger corpus
- Full-text (PDF) ingestion for richer answers
- Scoring papers by all of their chunks, not only the best one
- A larger evaluation set with graded relevance and nDCG / MRR
- Evaluation of the question answering (faithfulness, citation accuracy)
