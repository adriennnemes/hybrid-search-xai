"""
Retrieval evaluation against the running backend (POST /search).

Same method as retrieval_evaluation.ipynb, as one reproducible command:
1) Query /search for every (query, alpha) pair and save the results
2) Join them with the manual relevance judgments
3) Write pairs that are not judged yet to a CSV for labeling (with abstracts)
4) Report P@5 / P@10 per alpha, next to the exploratory runs if their CSVs exist

Usage (backend running, e.g. via docker-compose, from the project root):
    python evaluation/run_evaluation.py

Only needs `requests` and `pandas`.

Metrics:
- P@K: precision over the unique papers actually returned (notebook method).
- P@10 (/10): relevant papers in the top 10 divided by 10 (fixed denominator).
  Lists with fewer than 10 unique papers are not rewarded for being short.
- A metric is NaN while any of its papers is not judged yet (no partial
  averages): label the pairs in to_label_<run>.csv, then re-run.
"""

from datetime import datetime
from pathlib import Path
import json
import sys

import pandas as pd
import requests

BACKEND_URL = "http://127.0.0.1:8000"
TIMEOUT_S = 60
TOP_K = 10
ALPHAS = [0.0, 0.7, 1.0]  # lexical, hybrid, semantic

# Keep this list stable across runs (same as the notebook)
QUERIES = [
    "post hoc explanation",
    "model interpretability",
    "counterfactual explanation",
    "feature attribution",
    "explainable ai evaluation",
    "human-centered explainable ai",
    "causal explanation",
    "fairness explanation",
    "model debugging",
    "explanation methods",
]

EVAL_DIR = Path(__file__).resolve().parent
PAPERS_FILE = EVAL_DIR.parent / "app" / "data" / "papers.json"
JUDGMENTS_CSV = EVAL_DIR / "manual_relevance_judgments_union_minilm_mpnet_with_abstracts.csv"

# Exploratory runs from development, shown for comparison (skipped if missing)
PREVIOUS_RUNS = {
    "MiniLM/224 (exploratory run)": EVAL_DIR / "retrieval_eval_results_sentence-transformers_all-MiniLM-L6-v2_2026-01-27_210329.csv",
    "MPNet/360 (exploratory run)": EVAL_DIR / "retrieval_eval_results_sentence-transformers_all-mpnet-base-v2_2026-01-28_150412.csv",
}


# -------------------- Step 1: run searches --------------------

def run_searches() -> pd.DataFrame:
    model = requests.get(f"{BACKEND_URL}/config", timeout=TIMEOUT_S).json().get("embedding_model", "unknown")

    rows = []
    for q in QUERIES:
        for a in ALPHAS:
            resp = requests.post(
                f"{BACKEND_URL}/search",
                json={"query": q, "top_k": TOP_K, "alpha": a},
                timeout=TIMEOUT_S,
            )
            resp.raise_for_status()
            for rank, it in enumerate(resp.json().get("items", []), start=1):
                ex = it.get("explain") or {}
                rows.append({
                    "model": model,
                    "query": q,
                    "alpha": a,
                    "rank": rank,
                    "abs_url": it.get("abs_url", ""),
                    "title": it.get("title", ""),
                    "final_score": it.get("score"),
                    "semantic_component": ex.get("semantic_component"),
                    "lexical_component": ex.get("lexical_component"),
                    "chunk_index": ex.get("chunk_index"),
                })
    return pd.DataFrame(rows)


# -------------------- Step 2-4: evaluate --------------------

def load_judgments() -> pd.DataFrame:
    judg = pd.read_csv(JUDGMENTS_CSV)[["query", "abs_url", "label"]].copy()
    judg["query"] = judg["query"].astype(str).str.strip()
    judg["abs_url"] = judg["abs_url"].astype(str).str.strip()
    judg["label"] = pd.to_numeric(judg["label"], errors="coerce")
    judg.loc[~judg["label"].isin([0, 1]), "label"] = float("nan")
    return judg


def _precision(top: pd.DataFrame, k: int) -> float:
    t = top.head(k)
    if len(t) == 0 or t["label"].isna().any():
        return float("nan")
    return float(t["label"].sum()) / len(t)


def evaluate(results: pd.DataFrame, judg: pd.DataFrame, name: str) -> pd.DataFrame:
    res = results[results["rank"] <= TOP_K][["query", "alpha", "rank", "abs_url"]].copy()
    res["query"] = res["query"].astype(str).str.strip()
    res["abs_url"] = res["abs_url"].astype(str).str.strip()
    merged = res.merge(judg, on=["query", "abs_url"], how="left")

    rows = []
    for (alpha, query), g in merged.groupby(["alpha", "query"]):
        # chunk -> paper dedup (a no-op for the current API, needed for old runs)
        top = g.sort_values("rank").drop_duplicates("abs_url").head(TOP_K)
        rows.append({
            "run": name,
            "alpha": float(alpha),
            "P@5": _precision(top, 5),
            "P@10": _precision(top, 10),
            "P@10 (/10)": float("nan") if top["label"].isna().any() else float(top["label"].sum()) / TOP_K,
            "docs@10": len(top),
            "unjudged": int(top["label"].isna().sum()),
        })

    per_query = pd.DataFrame(rows)
    strict_mean = lambda s: s.mean(skipna=False)  # NaN if any query is incomplete
    return per_query.groupby(["run", "alpha"], as_index=False).agg({
        "P@5": strict_mean,
        "P@10": strict_mean,
        "P@10 (/10)": strict_mean,
        "docs@10": "mean",
        "unjudged": "sum",
    })


def write_unjudged(results: pd.DataFrame, judg: pd.DataFrame, path: Path) -> int:
    top = results[results["rank"] <= TOP_K][["query", "abs_url", "title"]].drop_duplicates(["query", "abs_url"])
    todo = top.merge(judg, on=["query", "abs_url"], how="left")
    todo = todo[todo["label"].isna()].drop(columns="label")
    if todo.empty:
        return 0

    papers = {p.get("abs_url"): p for p in json.loads(PAPERS_FILE.read_text(encoding="utf-8"))}
    todo["pdf_url"] = todo["abs_url"].map(lambda u: (papers.get(u) or {}).get("pdf_url", ""))
    todo["abstract"] = todo["abs_url"].map(lambda u: (papers.get(u) or {}).get("summary", ""))
    todo["label"] = ""  # fill with 0/1
    todo[["query", "abs_url", "pdf_url", "title", "abstract", "label"]].to_csv(path, index=False)
    return len(todo)


def main() -> int:
    run_id = datetime.now().strftime("%Y-%m-%d_%H%M%S")

    print(f"Querying {BACKEND_URL}/search ({len(QUERIES)} queries x {len(ALPHAS)} alphas) ...")
    results = run_searches()
    model = results["model"].iloc[0] if not results.empty else "unknown"
    results_csv = EVAL_DIR / f"retrieval_eval_results_{model.replace('/', '_')}_{run_id}.csv"
    results.to_csv(results_csv, index=False)
    print(f"Saved results: {results_csv.name}")

    judg = load_judgments()

    to_label_csv = EVAL_DIR / f"to_label_{run_id}.csv"
    n_todo = write_unjudged(results, judg, to_label_csv)
    if n_todo:
        print(f"\n{n_todo} pairs are not judged yet -> {to_label_csv.name}")
        print(f"Fill 'label' with 0/1, append the rows to {JUDGMENTS_CSV.name}, then re-run.")

    tables = [evaluate(results, judg, f"{model.split('/')[-1]} (now)")]
    for name, path in PREVIOUS_RUNS.items():
        if path.exists():
            tables.append(evaluate(pd.read_csv(path), judg, name))

    summary = pd.concat(tables, ignore_index=True).sort_values(["alpha", "run"])
    pd.options.display.float_format = "{:.3f}".format
    print("\n" + summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
