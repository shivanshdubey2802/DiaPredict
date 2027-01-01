"""Grounded Research Knowledge Retrieval (RAG) over real DiaPredict artifacts.

Indexes only actual project metadata: Model Card, Research Profile, Dataset
documentation, saved Experiment records, and preprocessing methodology.
Never fabricates external papers or citations.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from src import experiments, research
from src.config import DISCLAIMER, FEATURES, ZERO_INVALID, ZERO_VALID
from src.experiments import PREPROCESSING_VERSION
from src.predict import FEATURE_SPECS

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _build_knowledge_corpus(assets: dict) -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []

    # 1. Dataset documentation & preprocessing methodology
    ds_name = assets.get("dataset_name") or "No active dataset"
    ds_id = assets.get("dataset_id") or "none"
    ds_sha = assets.get("dataset_sha256") or "none"
    feats = list(assets.get("features") or FEATURES)
    z_inv = [c for c in ZERO_INVALID if c in feats]
    z_val = [c for c in feats if c not in z_inv]

    docs.append({
        "doc_id": f"dataset:{ds_id}",
        "source_type": "Dataset Documentation",
        "title": f"Active Dataset Provenance ({ds_name})",
        "experiment_id": None,
        "text": (
            f"Active dataset: {ds_name} (id={ds_id}, sha256={ds_sha[:16]}). "
            f"Input features ({len(feats)}): {', '.join(feats)}. Target: {assets.get('target', 'Outcome')}. "
            f"Preprocessing version: {PREPROCESSING_VERSION}. "
            f"Physiologically invalid zero columns treated as NaN and imputed from training medians: {z_inv}. "
            f"Zero-valid columns preserved: {z_val}. Pregnancies=0 is valid and preserved."
        ),
    })

    # 2. Feature specifications (for Pima / known clinical features)
    known_specs = [
        f"{k} ({FEATURE_SPECS[k]['unit']}): {FEATURE_SPECS[k]['help']}"
        for k in feats
        if k in FEATURE_SPECS
    ]
    if known_specs:
        docs.append({
            "doc_id": "schema:feature_specs",
            "source_type": "Feature Dictionary",
            "title": "Clinical Feature Specifications & Units",
            "experiment_id": None,
            "text": " ".join(known_specs),
        })

    # 3. Historical & current experiment records
    exps = experiments.load_experiments()
    for exp in exps[:10]:
        eid = exp.get("experiment_id", "unknown")
        models_txt = "; ".join(
            f"{m}: AUC={v.get('test_metrics', {}).get('roc_auc', 0):.3f}, "
            f"Recall={v.get('test_metrics', {}).get('recall', 0):.3f}, "
            f"Precision={v.get('test_metrics', {}).get('precision', 0):.3f}, "
            f"F1={v.get('test_metrics', {}).get('f1', 0):.3f}"
            for m, v in exp.get("models", {}).items()
        )
        docs.append({
            "doc_id": f"experiment:{eid}",
            "source_type": "Experiment Record",
            "title": f"Experiment {eid}",
            "experiment_id": eid,
            "text": (
                f"Experiment {eid} (timestamp={exp.get('timestamp_utc')}, seed={exp.get('random_state')}, "
                f"split={exp.get('split')}, preprocessing={exp.get('preprocessing_version')}, "
                f"dataset_sha256={str(exp.get('dataset_sha256', ''))[:12]}). Metrics: {models_txt}."
            ),
        })

    # 4. Live Model Card & Research Profile (if models match active dataset)
    rep = assets.get("report")
    if assets.get("df") is not None and assets.get("models") and rep and rep.get("dataset_sha256") == assets.get("dataset_sha256"):
        try:
            card = research.model_card_data(assets["models"], assets["X_test"], assets["y_test"], rep)
            docs.append({
                "doc_id": f"model_card:{card['experiment_id']}",
                "source_type": "Model Card",
                "title": f"DiaPredict Model Card ({card['model_version']})",
                "experiment_id": card["experiment_id"],
                "text": (
                    f"Purpose: {card['model_purpose']} Intended use: {card['intended_use']} "
                    f"Out-of-scope: {card['out_of_scope_use']} "
                    f"Limitations: {' '.join(card['known_limitations'])} "
                    f"Ethical considerations: {card['ethical_considerations']}"
                ),
            })
        except Exception:
            pass

    # 5. Methodology & safety boundaries
    docs.append({
        "doc_id": "methodology:safety_and_evaluation",
        "source_type": "Project Methodology",
        "title": "Leakage-Free Pipeline, Explainability & Safety Boundaries",
        "experiment_id": None,
        "text": (
            f"All preprocessing (ZeroToNaN, median imputation, StandardScaler) fits strictly on the training split "
            f"inside sklearn Pipelines to prevent data leakage. Permutation importance and Shapley attributions describe "
            f"model reliance on this dataset, not medical causation. {DISCLAIMER}"
        ),
    })
    return docs


def retrieve_research_context(query: str, assets: dict, top_k: int = 4) -> list[dict[str, Any]]:
    """Retrieve the top-k most relevant grounded research documents using TF-IDF cosine similarity."""
    corpus = _build_knowledge_corpus(assets)
    q_tokens = _tokenize(query)
    if not q_tokens or not corpus:
        return []

    doc_tokens = [_tokenize(f"{d['title']} {d['text']}") for d in corpus]
    n_docs = len(corpus)
    df_counts: Counter[str] = Counter()
    for toks in doc_tokens:
        df_counts.update(set(toks))

    def _tfidf_vec(toks: list[str]) -> dict[str, float]:
        tf = Counter(toks)
        total = max(len(toks), 1)
        return {
            term: (cnt / total) * (math.log((n_docs + 1) / (df_counts[term] + 1)) + 1.0)
            for term, cnt in tf.items()
        }

    q_vec = _tfidf_vec(q_tokens)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    scored: list[tuple[float, dict[str, Any]]] = []
    for doc, toks in zip(corpus, doc_tokens):
        d_vec = _tfidf_vec(toks)
        d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
        dot = sum(q_vec[t] * d_vec[t] for t in q_vec if t in d_vec)
        score = dot / (q_norm * d_norm)
        scored.append((score, doc))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = []
    for score, doc in scored[:top_k]:
        results.append({
            "doc_id": doc["doc_id"],
            "source_type": doc["source_type"],
            "title": doc["title"],
            "experiment_id": doc["experiment_id"],
            "relevance_score": round(float(score), 4),
            "snippet": doc["text"][:280] + ("..." if len(doc["text"]) > 280 else ""),
        })
    return results
