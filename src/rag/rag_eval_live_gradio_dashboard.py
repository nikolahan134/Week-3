#!/usr/bin/env python3
"""
Live RAG Evaluation Gradio Dashboard

Edit the PATHS and USER RAG FUNCTION section, then run:

    pip install gradio pandas numpy matplotlib
    python rag_eval_live_gradio_dashboard.py

What this script does:
  1. Loads your manifest.json, rag_eval_queries.jsonl, and markdown documents.
  2. Calls YOUR RAG+LLM function for every test query.
  3. Extracts retrieved document IDs and generated answer.
  4. Calculates retrieval metrics: HitRate@K, Recall@K, Precision@K, MRR, nDCG@K.
  5. Shows visual Gradio UI for metrics, failures, per-query debugging, and document preview.
  6. Lets you save/load run outputs so you can compare changes over time.

Your RAG function can return any of these shapes:

    {
      "answer": "North Atrium",
      "retrieved_doc_ids": ["doc_company_policy_001", "doc_hr_016"],
      "contexts": [{"doc_id": "doc_company_policy_001", "text": "..."}],
      "latency_ms": 123
    }

or:

    (answer, ["doc_company_policy_001", "doc_hr_016"])

or:

    ["doc_company_policy_001", "doc_hr_016"]

The dashboard is intentionally permissive and will try to extract doc IDs from nested results.
"""

from __future__ import annotations

import ast
import json
import math
import re
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import gradio as gr
import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

BASE_DIR = Path(__file__).resolve().parents[2]

MANIFEST_PATH = BASE_DIR / "rag_documents" / "manifest.json"
QUERIES_PATH = BASE_DIR / "rag_documents" / "rag_eval_queries.jsonl"
DOCS_DIR = BASE_DIR / "rag_documents" / "docs"

# If your docs are not in a docs/ folder yet, this fallback lets the dashboard
# preview the single example markdown file you uploaded next to the script.
EXTRA_DOC_PATHS = [
    BASE_DIR / "company_policy_hybrid_work_exception_rules.md",
]

OUTPUT_DIR = BASE_DIR / "rag_eval_runs"
DEFAULT_K_VALUES = [1, 3, 5, 10]


# =============================================================================
# USER RAG FUNCTION: replace this function with your real RAG+LLM call
# =============================================================================

def call_my_rag_llm(query: str, top_k: int = 10, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Replace this with your own RAG setup.

    Args:
        query: The test question from rag_eval_queries.jsonl.
        top_k: Number of retrieved docs/chunks to return.
        metadata: Optional row metadata: query_id, category, gold_answer, etc.

    Return one of:
        dict with answer + retrieved_doc_ids
        tuple(answer, retrieved_doc_ids)
        list of retrieved doc ids

    Example integration:

        result = my_rag_chain.invoke({"question": query})
        return {
            "answer": result["answer"],
            "retrieved_doc_ids": [doc.metadata["doc_id"] for doc in result["source_documents"]],
            "contexts": [doc.page_content for doc in result["source_documents"]],
        }
    """

    # Demo fallback: a tiny keyword matcher over loaded markdown docs.
    # Delete this block when you plug in your real function.
    docs = metadata.get("_doc_texts", {}) if metadata else {}
    scored = []
    q_terms = set(re.findall(r"[a-zA-Z0-9-]+", query.lower()))
    for doc_id, text in docs.items():
        text_lower = text.lower()
        score = sum(1 for term in q_terms if term in text_lower)
        if score:
            scored.append((score, doc_id))
    scored.sort(reverse=True)
    retrieved = [doc_id for _, doc_id in scored[:top_k]]
    return {
        "answer": "DEMO ANSWER - replace call_my_rag_llm() with your real RAG+LLM function.",
        "retrieved_doc_ids": retrieved,
        "latency_ms": 0,
    }


# If you prefer to import your function from another file, uncomment this and
# set RAG_FUNCTION = imported_function.
# from basic_rag_with_langchain import answer_question
from advanced_rag_techniques import answer_question
# RAG_FUNCTION = answer_question
RAG_FUNCTION: Callable[..., Any] = answer_question


# =============================================================================
# Loading and normalization helpers
# =============================================================================

DOC_ID_RE = re.compile(r"doc_[A-Za-z0-9_]+_\d+")


def read_json_or_jsonl(path: str | Path) -> Any:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in [".jsonl", ".ndjson"]:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def normalize_doc_id_list(value: Any) -> List[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, list):
        ids: List[str] = []
        for item in value:
            ids.extend(normalize_doc_id_list(item))
        return unique_keep_order(ids)
    if isinstance(value, tuple):
        return normalize_doc_id_list(list(value))
    if isinstance(value, dict):
        for key in ["doc_id", "document_id", "id", "source_id", "source", "filename"]:
            if key in value:
                ids = normalize_doc_id_list(value[key])
                if ids:
                    return ids
        ids = []
        for v in value.values():
            ids.extend(normalize_doc_id_list(v))
        return unique_keep_order(ids)
    s = str(value).strip()
    if not s:
        return []
    if s.startswith("[") or s.startswith("{"):
        try:
            return normalize_doc_id_list(json.loads(s))
        except Exception:
            try:
                return normalize_doc_id_list(ast.literal_eval(s))
            except Exception:
                pass
    regex_ids = DOC_ID_RE.findall(s)
    if regex_ids:
        return unique_keep_order(regex_ids)
    return unique_keep_order([x.strip() for x in re.split(r"[,;|\n\t ]+", s) if x.strip()])


def unique_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        item = str(item).strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def load_manifest(path: str | Path) -> Tuple[Dict[str, Any], pd.DataFrame]:
    manifest = read_json_or_jsonl(path)
    docs_df = pd.DataFrame(manifest.get("documents", []))
    for col in ["id", "filename", "category", "title"]:
        if col not in docs_df.columns:
            docs_df[col] = ""
    return manifest, docs_df


def load_queries(path: str | Path) -> pd.DataFrame:
    records = read_json_or_jsonl(path)
    df = pd.DataFrame(records)
    if "relevant_doc_ids" not in df.columns:
        raise ValueError("Query file must contain relevant_doc_ids.")
    df["query_id"] = df.get("query_id", pd.Series(range(len(df)))).astype(str)
    df["relevant_doc_ids"] = df["relevant_doc_ids"].apply(normalize_doc_id_list)
    for col in ["query", "category", "gold_answer", "difficulty", "keywords"]:
        if col not in df.columns:
            df[col] = ""
    if "ideal_k" not in df.columns:
        df["ideal_k"] = 5
    return df


def load_markdown_docs(docs_df: pd.DataFrame) -> Dict[str, str]:
    docs: Dict[str, str] = {}
    for _, row in docs_df.iterrows():
        doc_id = str(row.get("id", ""))
        filename = str(row.get("filename", ""))
        candidates = [
            BASE_DIR / filename,
            DOCS_DIR / filename,
            DOCS_DIR / Path(filename).name,
            BASE_DIR / Path(filename).name,
        ]
        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                docs[doc_id] = candidate.read_text(encoding="utf-8", errors="replace")
                break

    # Extra single-file fallback. This is useful while prototyping with one doc.
    for p in EXTRA_DOC_PATHS:
        if p.exists() and p.is_file():
            text = p.read_text(encoding="utf-8", errors="replace")
            found_id = None
            match = re.search(r"^id:\s*(\S+)", text, re.MULTILINE)
            if match:
                found_id = match.group(1).strip()
            if not found_id and not docs_df.empty:
                basename = p.name
                hit = docs_df[docs_df["filename"].astype(str).str.endswith(basename)]
                if not hit.empty:
                    found_id = str(hit.iloc[0]["id"])
            if found_id and found_id not in docs:
                docs[found_id] = text
    return docs


# =============================================================================
# Result extraction from your RAG function
# =============================================================================

def extract_answer(result: Any) -> str:
    if result is None:
        return ""
    if isinstance(result, tuple) and len(result) >= 1:
        return str(result[0])
    if isinstance(result, dict):
        for key in ["answer", "generated_answer", "response", "output", "text", "result"]:
            if key in result and result[key] is not None and not isinstance(result[key], (list, dict)):
                return str(result[key])
    return "" if isinstance(result, list) else str(result)


def extract_retrieved_doc_ids(result: Any) -> List[str]:
    if result is None:
        return []
    if isinstance(result, tuple) and len(result) >= 2:
        return normalize_doc_id_list(result[1])
    if isinstance(result, list):
        return normalize_doc_id_list(result)
    if isinstance(result, dict):
        for key in [
            "retrieved_doc_ids",
            "retrieved_docs",
            "doc_ids",
            "source_doc_ids",
            "sources",
            "source_documents",
            "documents",
            "contexts",
            "results",
            "matches",
            "hits",
        ]:
            if key in result:
                ids = normalize_doc_id_list(result[key])
                if ids:
                    return ids
        return normalize_doc_id_list(result)
    return normalize_doc_id_list(result)


def extract_context_preview(result: Any, limit: int = 600) -> str:
    if not isinstance(result, dict):
        return ""
    candidates = []
    for key in ["contexts", "source_documents", "documents", "results", "matches", "hits"]:
        val = result.get(key)
        if isinstance(val, list):
            for item in val[:5]:
                if isinstance(item, dict):
                    text = item.get("text") or item.get("page_content") or item.get("content") or item.get("chunk") or str(item)
                else:
                    text = str(item)
                candidates.append(text[:limit])
    return "\n\n---\n\n".join(candidates)


def extract_latency(result: Any, measured_ms: float) -> float:
    if isinstance(result, dict):
        for key in ["latency_ms", "latency", "elapsed_ms", "duration_ms"]:
            if key in result:
                val = safe_float(result[key])
                if not math.isnan(val):
                    return val
    return measured_ms


# =============================================================================
# Metrics
# =============================================================================

def dcg(relevances: List[int]) -> float:
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances))


def metrics_for_one(relevant: List[str], retrieved: List[str], k: int) -> Dict[str, float]:
    relevant_set = set(relevant)
    topk = retrieved[:k]
    hits = [1 if doc_id in relevant_set else 0 for doc_id in topk]
    hit_count = sum(hits)
    first_rank = next((i + 1 for i, doc_id in enumerate(retrieved) if doc_id in relevant_set), None)
    ideal_dcg = dcg([1] * min(len(relevant_set), k))
    return {
        f"HitRate@{k}": 1.0 if hit_count > 0 else 0.0,
        f"Recall@{k}": hit_count / len(relevant_set) if relevant_set else 0.0,
        f"Precision@{k}": hit_count / k if k else 0.0,
        f"nDCG@{k}": dcg(hits) / ideal_dcg if ideal_dcg else 0.0,
    }


def evaluate_results(results_df: pd.DataFrame, queries_df: pd.DataFrame, k_values: List[int]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    merged = queries_df.merge(results_df, on="query_id", how="left", suffixes=("", "_result"))
    merged["run_name"] = merged["run_name"].fillna("missing_result")
    merged["retrieved_doc_ids"] = merged["retrieved_doc_ids"].apply(lambda x: x if isinstance(x, list) else [])
    rows = []
    for _, row in merged.iterrows():
        record = row.to_dict()
        relevant = record.get("relevant_doc_ids", [])
        retrieved = record.get("retrieved_doc_ids", [])
        first_rank = next((i + 1 for i, doc_id in enumerate(retrieved) if doc_id in set(relevant)), np.nan)
        record["MRR"] = 0.0 if pd.isna(first_rank) else 1.0 / float(first_rank)
        for k in k_values:
            record.update(metrics_for_one(relevant, retrieved, int(k)))
        record["first_relevant_rank"] = first_rank
        record["missed"] = bool(pd.isna(first_rank))
        record["expected_docs"] = ", ".join(relevant)
        record["retrieved_docs"] = ", ".join(retrieved)
        rows.append(record)
    detail = pd.DataFrame(rows)
    metric_cols = ["MRR"]
    for prefix in ["HitRate", "Recall", "Precision", "nDCG"]:
        metric_cols.extend([f"{prefix}@{k}" for k in k_values])
    metric_cols = [c for c in metric_cols if c in detail.columns]

    overall = detail.groupby("run_name", dropna=False)[metric_cols].mean().reset_index()
    if "latency_ms" in detail.columns:
        lat = detail.groupby("run_name", dropna=False)["latency_ms"].mean().reset_index().rename(columns={"latency_ms": "AvgLatencyMs"})
        overall = overall.merge(lat, on="run_name", how="left")
    by_category = detail.groupby(["run_name", "category"], dropna=False)[metric_cols].mean().reset_index()
    return overall, by_category, detail


# =============================================================================
# Running tests
# =============================================================================

def call_rag_function(query: str, top_k: int, metadata: Dict[str, Any]) -> Any:
    """Supports common function signatures without forcing you to match one exactly."""
    attempts = [
        lambda: RAG_FUNCTION(query=query, top_k=top_k, metadata=metadata),
        lambda: RAG_FUNCTION(query, top_k=top_k, metadata=metadata),
        lambda: RAG_FUNCTION(query, top_k),
        lambda: RAG_FUNCTION(query),
    ]
    last_error = None
    for attempt in attempts:
        try:
            return attempt()
        except TypeError as exc:
            last_error = exc
            continue
    raise last_error or RuntimeError("RAG function could not be called")


def run_live_evaluation(
    run_name: str,
    max_queries: int,
    category: str,
    top_k: int,
    queries_df: pd.DataFrame,
    doc_texts: Dict[str, str],
):
    if not run_name.strip():
        run_name = time.strftime("run_%Y%m%d_%H%M%S")

    work_df = queries_df.copy()

    if category and category != "All":
        work_df = work_df[work_df["category"].astype(str) == category]

    if max_queries and max_queries > 0:
        work_df = work_df.head(int(max_queries))

    rows = []
    total = len(work_df)

    for idx, (_, qrow) in enumerate(work_df.iterrows(), start=1):
        query = str(qrow.get("query", ""))
        qid = str(qrow.get("query_id", ""))

        yield f"Running query {idx}/{total}: `{qid}`", pd.DataFrame(rows)

        metadata = qrow.to_dict()
        metadata["_doc_texts"] = doc_texts

        start = time.perf_counter()
        error = ""
        raw_result: Any = None

        try:
            raw_result = call_rag_function(query, top_k, metadata)
        except Exception:
            error = traceback.format_exc(limit=3)
            print(error)

        measured_ms = (time.perf_counter() - start) * 1000

        rows.append(
            {
                "run_name": run_name,
                "query_id": qid,
                "retrieved_doc_ids": extract_retrieved_doc_ids(raw_result),
                "answer": extract_answer(raw_result),
                "latency_ms": extract_latency(raw_result, measured_ms),
                "context_preview": extract_context_preview(raw_result),
                "error": error,
                "raw_result": json.dumps(
                    raw_result,
                    ensure_ascii=False,
                    default=str,
                )[:5000] if raw_result is not None else "",
            }
        )

        yield f"Completed {idx}/{total}: `{qid}`", pd.DataFrame(rows)

    yield f"Evaluation complete ✅ {total}/{total}", pd.DataFrame(rows)

def save_run_results(results_df: pd.DataFrame, run_name: str) -> str:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", run_name.strip() or "run")
    path = OUTPUT_DIR / f"{safe_name}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in results_df.to_dict(orient="records"):
            row = dict(row)
            # Keep output readable; raw_result/context can be large but useful.
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return str(path)


def read_results_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        raw = pd.read_csv(path).to_dict(orient="records")
    else:
        obj = read_json_or_jsonl(path)
        raw = obj.get("results", obj) if isinstance(obj, dict) else obj
    rows = []
    for r in raw:
        if not isinstance(r, dict):
            continue
        qid = r.get("query_id") or r.get("id") or r.get("qid")
        if not qid:
            continue
        rows.append(
            {
                "run_name": str(r.get("run_name") or path.stem),
                "query_id": str(qid),
                "retrieved_doc_ids": normalize_doc_id_list(
                    r.get("retrieved_doc_ids") or r.get("retrieved_docs") or r.get("doc_ids") or r.get("contexts") or r.get("results") or r
                ),
                "answer": str(r.get("answer") or r.get("generated_answer") or r.get("response") or ""),
                "latency_ms": safe_float(r.get("latency_ms") or r.get("latency") or np.nan),
                "context_preview": str(r.get("context_preview") or ""),
                "error": str(r.get("error") or ""),
                "raw_result": str(r.get("raw_result") or ""),
            }
        )
    if not rows:
        raise ValueError(f"No usable results found in {path}")
    return pd.DataFrame(rows)


# =============================================================================
# Visualization helpers
# =============================================================================

def display_df(df: pd.DataFrame, max_col_width: int = 140) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    for col in out.columns:
        out[col] = out[col].apply(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, (list, dict)) else x)
        out[col] = out[col].apply(lambda x: (str(x)[: max_col_width - 3] + "...") if isinstance(x, str) and len(x) > max_col_width else x)
    return out


def make_metric_plot(overall: pd.DataFrame, metric: str):
    if plt is None or overall is None or overall.empty or metric not in overall.columns:
        return None
    fig, ax = plt.subplots(figsize=(9, 4.5))
    data = overall.sort_values(metric, ascending=False)
    ax.bar(data["run_name"].astype(str), data[metric].astype(float))
    ax.set_title(f"{metric} by run")
    ax.set_xlabel("Run")
    ax.set_ylabel(metric)
    ax.set_ylim(0, max(1.0, float(data[metric].max()) * 1.1 if len(data) else 1.0))
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    return fig


def make_category_plot(by_category: pd.DataFrame, metric: str):
    if plt is None or by_category is None or by_category.empty or metric not in by_category.columns:
        return None
    pivot = by_category.pivot_table(index="category", columns="run_name", values=metric, aggfunc="mean").fillna(0)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    pivot.plot(kind="bar", ax=ax)
    ax.set_title(f"{metric} by category")
    ax.set_xlabel("Category")
    ax.set_ylabel(metric)
    ax.set_ylim(0, max(1.0, float(pivot.max().max()) * 1.1 if not pivot.empty else 1.0))
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def make_rank_hist(detail: pd.DataFrame):
    if plt is None or detail is None or detail.empty:
        return None
    ranks = detail["first_relevant_rank"].dropna().astype(int)
    if ranks.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = list(range(1, int(ranks.max()) + 2))
    ax.hist(ranks, bins=bins, align="left", rwidth=0.8)
    ax.set_title("First relevant document rank distribution")
    ax.set_xlabel("Rank")
    ax.set_ylabel("Query count")
    fig.tight_layout()
    return fig


def choose_default_metric(overall: pd.DataFrame, k_values: List[int]) -> str:
    for preferred in ["Recall@5", "HitRate@5", f"Recall@{max(k_values)}", "MRR"]:
        if preferred in overall.columns:
            return preferred
    return "MRR"


# =============================================================================
# Gradio app
# =============================================================================

def build_app():
    manifest, docs_df = load_manifest(MANIFEST_PATH)
    queries_df = load_queries(QUERIES_PATH)
    k_values = [int(k) for k in manifest.get("suggested_k_values", DEFAULT_K_VALUES)]
    doc_texts = load_markdown_docs(docs_df)

    state = {
        "manifest": manifest,
        "docs_df": docs_df,
        "queries_df": queries_df,
        "doc_texts": doc_texts,
        "results_df": pd.DataFrame(),
        "overall": pd.DataFrame(),
        "by_category": pd.DataFrame(),
        "detail": pd.DataFrame(),
        "k_values": k_values,
        "last_saved": "",
    }

    category_choices = ["All"] + sorted(queries_df["category"].dropna().astype(str).unique().tolist())

    def corpus_summary():
        return pd.DataFrame(
            [
                {"item": "manifest", "value": str(MANIFEST_PATH)},
                {"item": "queries", "value": str(QUERIES_PATH)},
                {"item": "docs_dir", "value": str(DOCS_DIR)},
                {"item": "documents_in_manifest", "value": len(docs_df)},
                {"item": "documents_loaded_for_preview", "value": len(doc_texts)},
                {"item": "queries", "value": len(queries_df)},
                {"item": "categories", "value": queries_df["category"].nunique()},
                {"item": "k_values", "value": ", ".join(map(str, k_values))},
            ]
        )

    def run_tests(run_name, max_queries, category, top_k):
        yield (
            "Starting evaluation...",
            None, None, pd.DataFrame(), None, None, None,
            gr.update(), "", gr.update(), gr.update()
        )

        results = pd.DataFrame()

        for status, partial_results in run_live_evaluation(
            run_name=run_name,
            max_queries=int(max_queries or 0),
            category=category,
            top_k=int(top_k or max(k_values)),
            queries_df=queries_df,
            doc_texts=doc_texts,
        ):
            results = partial_results

            yield (
                status,
                None,
                None,
                display_df(results, 180),
                None,
                None,
                None,
                gr.update(),
                "",
                gr.update(),
                gr.update(),
            )

        overall, by_category, detail = evaluate_results(results, queries_df, k_values)
        save_path = save_run_results(results, str(results["run_name"].iloc[0]))

        state.update({
            "results_df": results,
            "overall": overall,
            "by_category": by_category,
            "detail": detail,
            "last_saved": save_path,
        })

        metric = choose_default_metric(overall, k_values)
        metric_choices = [c for c in overall.columns if c not in ["run_name", "AvgLatencyMs"]]

        detail_cols = [
            "run_name", "query_id", "category", "difficulty", "query", "expected_docs", "retrieved_docs",
            "first_relevant_rank", "missed", "gold_answer", "answer", "latency_ms", "error",
        ] + [c for c in detail.columns if c == "MRR" or c.startswith("Recall@") or c.startswith("nDCG@")]

        detail_cols = [c for c in detail_cols if c in detail.columns]

        yield (
            "Evaluation complete ✅",
            display_df(overall, 100),
            display_df(by_category, 100),
            display_df(detail[detail_cols], 180),
            make_metric_plot(overall, metric),
            make_category_plot(by_category, metric),
            make_rank_hist(detail),
            gr.update(choices=metric_choices, value=metric),
            f"Saved run results to: {save_path}",
            update_debug_choices()[0],
            update_debug_choices()[1],
        )

    def load_previous(files):
        if not files:
            raise gr.Error("Upload one or more previous run JSONL/CSV files.")
        frames = [read_results_file(f.name) for f in files]
        results = pd.concat(frames, ignore_index=True)
        overall, by_category, detail = evaluate_results(results, queries_df, k_values)
        state.update({"results_df": results, "overall": overall, "by_category": by_category, "detail": detail})
        metric = choose_default_metric(overall, k_values)
        metric_choices = [c for c in overall.columns if c not in ["run_name", "AvgLatencyMs"]]
        detail_cols = [
            "run_name", "query_id", "category", "difficulty", "query", "expected_docs", "retrieved_docs",
            "first_relevant_rank", "missed", "gold_answer", "answer", "latency_ms", "error",
        ] + [c for c in detail.columns if c == "MRR" or c.startswith("Recall@") or c.startswith("nDCG@")]
        detail_cols = [c for c in detail_cols if c in detail.columns]
        return (
            display_df(overall, 100),
            display_df(by_category, 100),
            display_df(detail[detail_cols], 180),
            make_metric_plot(overall, metric),
            make_category_plot(by_category, metric),
            make_rank_hist(detail),
            gr.update(choices=metric_choices, value=metric),
            update_debug_choices()[0],
            update_debug_choices()[1],
        )

    def refresh_plots(metric):
        return make_metric_plot(state["overall"], metric), make_category_plot(state["by_category"], metric), make_rank_hist(state["detail"])

    def update_debug_choices():
        detail = state["detail"]
        runs = ["All"] + sorted(detail["run_name"].dropna().astype(str).unique().tolist()) if not detail.empty else ["All"]
        cats = category_choices
        return gr.update(choices=runs, value="All"), gr.update(choices=cats, value="All")

    def filter_debug(run_name, category, only_misses, search_text):
        detail = state["detail"].copy()
        if detail.empty:
            return pd.DataFrame(), "Run a test first."
        if run_name and run_name != "All":
            detail = detail[detail["run_name"].astype(str) == run_name]
        if category and category != "All":
            detail = detail[detail["category"].astype(str) == category]
        if only_misses:
            detail = detail[detail["missed"]]
        if search_text:
            s = search_text.lower()
            detail = detail[detail.apply(lambda r: s in json.dumps(r.to_dict(), ensure_ascii=False, default=str).lower(), axis=1)]
        cols = ["run_name", "query_id", "category", "query", "expected_docs", "retrieved_docs", "first_relevant_rank", "gold_answer", "answer", "context_preview", "error"]
        cols = [c for c in cols if c in detail.columns]
        md = f"Showing **{len(detail)}** cases."
        return display_df(detail[cols], 220), md

    def show_case(query_id, run_name):
        if not query_id:
            return "Select a query.", ""
        qrow = queries_df[queries_df["query_id"].astype(str) == str(query_id)]
        if qrow.empty:
            return "Query not found.", ""
        q = qrow.iloc[0].to_dict()
        md = f"### {q.get('query_id')}\n\n"
        md += f"**Query:** {q.get('query')}\n\n"
        md += f"**Category:** {q.get('category')}  \n"
        md += f"**Difficulty:** {q.get('difficulty')}  \n"
        md += f"**Expected doc IDs:** {', '.join(q.get('relevant_doc_ids', []))}  \n"
        md += f"**Gold answer:** {q.get('gold_answer')}\n\n"
        if isinstance(q.get("keywords"), list):
            md += f"**Keywords:** {', '.join(q.get('keywords', []))}\n\n"

        detail = state["detail"]
        raw = ""
        if not detail.empty:
            subset = detail[detail["query_id"].astype(str) == str(query_id)]
            if run_name and run_name != "All":
                subset = subset[subset["run_name"].astype(str) == str(run_name)]
            for _, r in subset.iterrows():
                md += f"---\n\n#### Run: {r.get('run_name')}\n\n"
                md += f"**First relevant rank:** {r.get('first_relevant_rank')}  \n"
                md += f"**Retrieved:** {r.get('retrieved_docs')}  \n"
                md += f"**Answer:** {r.get('answer')}  \n"
                if r.get("error"):
                    md += f"\n**Error:** `{r.get('error')}`\n"
                if r.get("context_preview"):
                    md += f"\n**Context preview:**\n\n{r.get('context_preview')}\n"
                raw = str(r.get("raw_result", ""))
        return md, raw

    def show_doc(doc_id):
        if not doc_id:
            return "Select a document."
        meta = docs_df[docs_df["id"].astype(str) == str(doc_id)]
        meta_dict = meta.iloc[0].to_dict() if not meta.empty else {"id": doc_id}
        text = doc_texts.get(str(doc_id), "Document text was not loaded. Check DOCS_DIR or EXTRA_DOC_PATHS in the script.")
        return (
            f"### {meta_dict.get('title', doc_id)}\n\n"
            f"**ID:** {meta_dict.get('id')}  \n"
            f"**Category:** {meta_dict.get('category', '')}  \n"
            f"**Filename:** {meta_dict.get('filename', '')}\n\n---\n\n{text}"
        )

    def export_report():
        if state["detail"].empty:
            raise gr.Error("Run or load an evaluation first.")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        overall_path = OUTPUT_DIR / "overall_metrics.csv"
        category_path = OUTPUT_DIR / "category_metrics.csv"
        detail_path = OUTPUT_DIR / "query_details.csv"
        state["overall"].to_csv(overall_path, index=False)
        state["by_category"].to_csv(category_path, index=False)
        state["detail"].to_csv(detail_path, index=False)
        return [str(overall_path), str(category_path), str(detail_path)]

    with gr.Blocks(title="Live RAG Evaluation Dashboard") as demo:
        gr.Markdown(
            "# Live RAG Evaluation Dashboard\n"
            "Run your RAG+LLM function against the test corpus, evaluate retrieval quality, and visually debug changes."
        )

        with gr.Tab("Overview"):
            gr.Dataframe(value=corpus_summary(), label="Loaded corpus", wrap=True)
            gr.Dataframe(value=display_df(queries_df.head(10), 160), label="First 10 gold queries", wrap=True)

        with gr.Tab("Run RAG tests"):
            with gr.Row():
                run_name = gr.Textbox(label="Run name", value=time.strftime("rag_run_%Y%m%d_%H%M%S"))
                top_k = gr.Number(label="Top K returned by your retriever", value=max(k_values), precision=0)
            with gr.Row():
                category = gr.Dropdown(label="Category", choices=category_choices, value="All")
                max_queries = gr.Number(label="Max queries, 0 = all", value=0, precision=0)
            run_btn = gr.Button("Run evaluation using RAG_FUNCTION", variant="primary")
            progress_text = gr.Markdown("Not started")
            saved_path = gr.Markdown()

        with gr.Tab("Load previous runs"):
            previous_files = gr.File(label="Previous run files", file_count="multiple", file_types=[".jsonl", ".json", ".csv"])
            load_previous_btn = gr.Button("Load and compare previous runs")

        with gr.Tab("Metrics"):
            metric_select = gr.Dropdown(label="Metric", choices=[], value=None)
            with gr.Row():
                metric_plot = gr.Plot(label="Overall metric")
                category_plot = gr.Plot(label="Metric by category")
            rank_plot = gr.Plot(label="Rank distribution")
            overall_table = gr.Dataframe(label="Overall metrics", wrap=True)
            category_table = gr.Dataframe(label="Metrics by category", wrap=True)
            detail_table = gr.Dataframe(label="Per-query details", wrap=True)

        with gr.Tab("Debug failures"):
            with gr.Row():
                debug_run = gr.Dropdown(label="Run", choices=["All"], value="All")
                debug_category = gr.Dropdown(label="Category", choices=category_choices, value="All")
                only_misses = gr.Checkbox(label="Only misses", value=True)
            search_text = gr.Textbox(label="Search inside query / expected / retrieved / answer")
            filter_btn = gr.Button("Filter")
            debug_summary = gr.Markdown()
            debug_table = gr.Dataframe(label="Debug cases", wrap=True)

        with gr.Tab("Inspect one case"):
            with gr.Row():
                case_query = gr.Dropdown(label="Query", choices=queries_df["query_id"].astype(str).tolist())
                case_run = gr.Dropdown(label="Run", choices=["All"], value="All")
            show_case_btn = gr.Button("Show case")
            with gr.Row():
                case_md = gr.Markdown()
                raw_result = gr.Textbox(label="Raw result", lines=20)

        with gr.Tab("Documents"):
            doc_select = gr.Dropdown(label="Document", choices=docs_df["id"].astype(str).tolist())
            doc_md = gr.Markdown()

        with gr.Tab("Export"):
            export_btn = gr.Button("Export current report CSVs")
            exported = gr.File(label="Exported files", file_count="multiple")

        run_outputs = [
            progress_text,
            overall_table,
            category_table,
            detail_table,
            metric_plot,
            category_plot,
            rank_plot,
            metric_select,
            saved_path,
            debug_run,
            case_run,
        ]
        run_btn.click(run_tests, inputs=[run_name, max_queries, category, top_k], outputs=run_outputs)

        load_outputs = [
            overall_table,
            category_table,
            detail_table,
            metric_plot,
            category_plot,
            rank_plot,
            metric_select,
            debug_run,
            case_run,
        ]
        load_previous_btn.click(load_previous, inputs=[previous_files], outputs=load_outputs)
        metric_select.change(refresh_plots, inputs=[metric_select], outputs=[metric_plot, category_plot, rank_plot])
        filter_btn.click(filter_debug, inputs=[debug_run, debug_category, only_misses, search_text], outputs=[debug_table, debug_summary])
        show_case_btn.click(show_case, inputs=[case_query, case_run], outputs=[case_md, raw_result])
        doc_select.change(show_doc, inputs=[doc_select], outputs=[doc_md])
        export_btn.click(export_report, outputs=[exported])

    return demo


# if __name__ == "__main__":
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
app = build_app()
app.queue().launch(server_name="127.0.0.1", server_port=7860)
