"""Controlled Multi-Agent Orchestrator with task decomposition, RAG grounding,
permission separation, timeout handling, output verification, and audit logging."""
from __future__ import annotations

import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from typing import Any

from src.config import DISCLAIMER, MODELS_DIR

from .rag import retrieve_research_context
from .tools import TOOL_REGISTRY

AUDIT_LOG_PATH = MODELS_DIR / "agent_audit_log.json"
CONFIRM_TOKEN = "CONFIRMED_STATE_CHANGE"
TOOL_TIMEOUT_SECONDS = 25.0

_MODEL_DEPENDENT_TOOLS = frozenset({
    "compare_models",
    "get_cv_results",
    "analyze_confusion_tradeoffs",
    "get_feature_importance",
    "get_calibration_uncertainty",
    "explain_individual_prediction",
})


def _has_matching_trained_models(assets: dict) -> bool:
    return bool(
        assets.get("df") is not None
        and assets.get("models")
        and assets.get("report")
        and assets["report"].get("dataset_sha256") == assets.get("dataset_sha256")
    )


def load_audit_log(limit: int = 50) -> list[dict]:
    if not AUDIT_LOG_PATH.exists():
        return []
    try:
        data = json.loads(AUDIT_LOG_PATH.read_text(encoding="utf-8"))
        return data[:limit]
    except Exception:
        return []


def _append_audit_entry(entry: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    existing = load_audit_log(limit=200)
    existing.insert(0, entry)
    AUDIT_LOG_PATH.write_text(json.dumps(existing[:200], indent=2), encoding="utf-8")


def select_tools(query: str) -> tuple[list[str], str]:
    """Select registered tools in controlled execution order and classify intent."""
    q = query.lower()

    if any(w in q for w in ("delete", "overwrite", "replace dataset", "drop ", "wipe", "destroy")):
        return [], "forbidden_destructive"

    if any(w in q for w in ("retrain", "run new experiment", "log experiment", "run experiment")):
        return ["log_isolated_experiment"], "state_changing"

    selected: list[str] = []
    is_vision_query = any(w in q for w in ("vision", "retinal", "grad-cam", "gradcam", "aptos", "image", "efficientnet", "dr "))
    is_history_query = any(w in q for w in ("history", "historical", "reproduc", "next experiment", "suggest", "past experiment"))
    has_tabular_terms = any(w in q for w in ("logistic", "random forest", "svm", "tabular", "roc", "auc", "precision", "recall", "confusion", "cv", "all three", "all models"))

    if any(w in q for w in ("missing", "zero", "schema", "duplicate", "dataset", "quality", "rows", "outlier", "imbalance", "analyse", "analyze")):
        selected.extend(["inspect_dataset_schema", "analyze_missing_values", "get_dataset_summary"])

    if has_tabular_terms or (
        any(w in q for w in ("compare", "model", "accuracy", "best"))
        and not is_vision_query
        and not is_history_query
    ):
        selected.extend(["compare_models", "analyze_confusion_tradeoffs", "get_cv_results"])

    if any(w in q for w in ("shap", "importance", "explain", "calibration", "brier", "uncertainty", "feature")):
        selected.extend(["get_feature_importance", "get_calibration_uncertainty"])
    if any(w in q for w in ("individual", "patient", "record", "what-if", "what if", "local", "predict")):
        selected.append("explain_individual_prediction")

    if is_history_query:
        selected.extend(["list_historical_experiments", "compare_historical_experiments", "suggest_next_experiments"])

    if is_vision_query:
        selected.extend(["check_vision_status", "get_vision_evaluation"])

    if any(w in q for w in ("research report", "generate report", "export", "summary", "latest")):
        selected.extend(["compile_experiment_summary", "generate_structured_report", "get_report_export_links"])
    elif "experiment" in q and "list_historical_experiments" not in selected:
        selected.extend(["list_historical_experiments", "compile_experiment_summary"])

    deduped = list(dict.fromkeys(selected))
    if not deduped:
        deduped = ["compile_experiment_summary", "compare_models", "check_vision_status"]
    return deduped, "read_only"


def _build_execution_timeline(tools_to_run: list[str], registry: dict, tool_trace: list[dict]) -> list[dict]:
    trace_by_tool = {t["tool"]: t for t in tool_trace}
    timeline: list[dict] = []
    step = 1
    seen_agents: dict[str, int] = {}
    for tool_name in tools_to_run:
        agent_name = registry[tool_name][0] if tool_name in registry else "Unknown"
        tr = trace_by_tool.get(tool_name, {"status": "pending", "duration_ms": 0.0})
        if agent_name not in seen_agents:
            seen_agents[agent_name] = len(timeline)
            timeline.append({
                "step": step,
                "agent": agent_name,
                "tools": [tool_name],
                "status": tr["status"],
                "duration_ms": tr["duration_ms"],
            })
            step += 1
        else:
            idx = seen_agents[agent_name]
            timeline[idx]["tools"].append(tool_name)
            timeline[idx]["duration_ms"] = round(timeline[idx]["duration_ms"] + tr["duration_ms"], 2)
            if tr["status"] != "ok":
                timeline[idx]["status"] = tr["status"]
    return timeline


def _deterministic_synthesis(
    query: str,
    tool_outputs: dict[str, Any],
    failed_tools: list[str],
    rag_sources: list[dict[str, Any]],
) -> str:
    """Synthesize a factual summary strictly from verified tool outputs and RAG sources."""
    parts = []
    if failed_tools:
        parts.append(
            "Tool Execution Notices: "
            + "; ".join(f"`{t}` failed ({tool_outputs[t].get('error', 'unknown error')})" for t in failed_tools)
            + "."
        )
    if "log_isolated_experiment" in tool_outputs and "error" not in tool_outputs["log_isolated_experiment"]:
        rec = tool_outputs["log_isolated_experiment"]
        parts.append(
            f"Isolated Experiment Logged: `{rec['experiment_id']}` at {rec['timestamp_utc']} "
            f"(seed={rec['random_state']}); production models were preserved."
        )
    if "get_dataset_summary" in tool_outputs and "error" not in tool_outputs["get_dataset_summary"]:
        ds = tool_outputs["get_dataset_summary"]
        parts.append(
            f"Dataset Summary (`{ds.get('dataset_id')}` — {ds.get('dataset_name')}): {ds['total']} records "
            f"({ds['positive']} positive / {ds['negative']} negative, {ds['positive_pct']}% positive, "
            f"imbalance ratio {ds['class_imbalance_ratio']}:1)."
        )
    if "analyze_missing_values" in tool_outputs and "error" not in tool_outputs["analyze_missing_values"]:
        mv = tool_outputs["analyze_missing_values"]
        parts.append(
            f"Data Quality & Outliers: {mv['explicit_nan_total']} explicit NaNs, {mv['duplicate_rows']} duplicates; "
            f"invalid zeros={mv['invalid_zero_counts']}; IQR outliers={mv['iqr_outlier_counts']}."
        )
    if "compare_models" in tool_outputs and "error" not in tool_outputs["compare_models"]:
        cm = tool_outputs["compare_models"]
        summary_lines = [
            f"{name}: Acc={v['accuracy']:.3f}, Prec={v['precision']:.3f}, Rec={v['recall']:.3f}, F1={v['f1']:.3f}, AUC={v['roc_auc']:.3f}"
            for name, v in cm["metrics"].items()
        ]
        parts.append(
            f"Held-Out Test Comparison (n={cm['n_test']}, thr={cm['threshold']}): "
            + " | ".join(summary_lines)
            + f". Highest recall: {cm['best_by_recall']}; highest ROC-AUC: {cm['best_by_roc_auc']}."
        )
    if "analyze_confusion_tradeoffs" in tool_outputs and "error" not in tool_outputs["analyze_confusion_tradeoffs"]:
        tr = tool_outputs["analyze_confusion_tradeoffs"]["confusion"]
        rf = tr.get("Random Forest")
        if rf:
            parts.append(
                f"Recall/Precision Trade-off: Random Forest achieves recall={rf['recall']:.3f} (TP={rf['tp']}, FN={rf['fn']}) "
                f"vs. SVM recall={tr.get('SVM (RBF)', {}).get('recall', 0):.3f} at threshold 0.50."
            )
    if "get_feature_importance" in tool_outputs and "error" not in tool_outputs["get_feature_importance"]:
        fi = tool_outputs["get_feature_importance"]
        best_model = tool_outputs.get("compare_models", {}).get("best_by_roc_auc", "Random Forest")
        top_list = fi["top_features_per_model"].get(best_model) or next(iter(fi["top_features_per_model"].values()), [])
        if top_list:
            top_str = ", ".join(f"{r['feature']} ({r['importance_mean']:.3f})" for r in top_list[:3])
            parts.append(f"Top Permutation Importance ({best_model}, {fi['source']}): {top_str}. ({fi['causation_note']})")
    if "explain_individual_prediction" in tool_outputs and "error" not in tool_outputs["explain_individual_prediction"]:
        ip = tool_outputs["explain_individual_prediction"]
        contribs = ", ".join(f"{c['feature']} ({c.get('shapley_value', c.get('effect', 0)):+.3f})" for c in ip["top_contributions"][:3])
        parts.append(
            f"Individual Test Record #{ip['test_index']} ({ip['model_name']}): predicted_prob={ip['predicted_probability']:.3f} "
            f"(actual={ip['actual_outcome']}), top attributions: {contribs}. "
            f"What-if ({ip['what_if_feature']}): prob shifts from {ip['what_if_range_summary']['min_prob']} to {ip['what_if_range_summary']['max_prob']}."
        )
    if "get_calibration_uncertainty" in tool_outputs and "error" not in tool_outputs["get_calibration_uncertainty"]:
        cu = tool_outputs["get_calibration_uncertainty"]
        parts.append(
            f"Calibration Brier Scores: {cu['brier_scores']}; Uncertain predictions (0.40–0.60): {cu['uncertain_counts']}."
        )
    if "compare_historical_experiments" in tool_outputs and "error" not in tool_outputs["compare_historical_experiments"]:
        he = tool_outputs["compare_historical_experiments"]
        if he.get("comparable"):
            parts.append(f"Historical Experiment Comparison: compared {he['compared_ids']} ({he['note']}).")
        else:
            parts.append(f"Historical Experiments: {he.get('note')}")
    if "suggest_next_experiments" in tool_outputs and "error" not in tool_outputs["suggest_next_experiments"]:
        sg = tool_outputs["suggest_next_experiments"]
        titles = "; ".join(s["title"] for s in sg["suggestions"])
        parts.append(f"Suggested Next Experiments (advisory only, not executed): {titles}.")
    if "check_vision_status" in tool_outputs and "error" not in tool_outputs["check_vision_status"]:
        vs = tool_outputs["check_vision_status"]
        if vs["inference_ready"]:
            parts.append("Vision Lab: EfficientNet-B0 checkpoint is loaded and ready for retinal DR inference and Grad-CAM.")
        else:
            parts.append(
                f"Vision Lab Status: {vs['status']} (dataset_available={vs['dataset_available']}, "
                f"checkpoint_exists={vs['checkpoint_exists']}, torchvision_installed={vs['torchvision_installed']}). "
                "Grad-CAM and image evaluation metrics are pending APTOS 2019 training."
            )
    if "compile_experiment_summary" in tool_outputs and "error" not in tool_outputs["compile_experiment_summary"]:
        exp = tool_outputs["compile_experiment_summary"]
        parts.append(
            f"Latest Experiment `{exp.get('latest_experiment_id')}` "
            f"(seed={exp.get('random_state')}, split={exp.get('split', {}).get('n_train')}/{exp.get('split', {}).get('n_test')}, "
            f"dataset SHA-256 `{str(exp.get('dataset_sha256', ''))[:12]}...`)."
        )
    if "generate_structured_report" in tool_outputs and "error" not in tool_outputs["generate_structured_report"]:
        rep = tool_outputs["generate_structured_report"]
        parts.append(f"Generated Research Report: `{rep['title']}` (best model: {rep['best_model']}). See Report Preview below.")
    if "get_report_export_links" in tool_outputs and "error" not in tool_outputs["get_report_export_links"]:
        links = tool_outputs["get_report_export_links"]
        parts.append(f"Export Endpoints: CSV (`{links['csv_report']}`), PDF (`{links['pdf_report']}`), JSON (`{links['experiments_json']}`).")
    if rag_sources:
        refs = ", ".join(s["doc_id"] for s in rag_sources[:3])
        parts.append(f"Grounded Sources: {refs}.")

    return "\n\n".join(parts) if parts else "No matching research tools produced output."


def _invoke_with_timeout(fn, assets: dict, kwargs: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(fn, assets, **kwargs) if kwargs else pool.submit(fn, assets)
    try:
        return fut.result(timeout=timeout_s)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def run_agent_query(
    query: str,
    assets: dict,
    confirm: bool = False,
    authorization_token: str | None = None,
    tool_registry: dict | None = None,
    timeout_seconds: float = TOOL_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Execute controlled multi-agent orchestration with RAG, timeouts, permission checks, and audit logging."""
    registry = tool_registry or TOOL_REGISTRY
    entry_id = f"agt-{uuid.uuid4().hex[:10]}"
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    tools_to_run, intent_type = select_tools(query)
    rag_sources = retrieve_research_context(query, assets, top_k=4)

    if intent_type == "forbidden_destructive":
        entry = {
            "audit_id": entry_id,
            "timestamp_utc": timestamp,
            "query": query,
            "selected_agents": [],
            "authorization_status": "blocked",
            "status": "blocked",
            "executed": False,
            "tool_trace": [],
            "concise_result": "Blocked destructive request (model overwrite/delete/dataset replacement prohibited).",
            "llm_mode": "safety_guard",
        }
        _append_audit_entry(entry)
        return {
            **entry,
            "confirmation_required": False,
            "execution_timeline": [],
            "rag_sources": rag_sources,
            "report_preview": None,
            "retrieved_measurements": {},
            "synthesized_explanation": (
                "Blocked: Destructive operations (overwriting production models, deleting experiments, or "
                "replacing datasets) are prohibited through the Agentic AI Assistant."
            ),
            "disclaimer": DISCLAIMER,
        }

    authorized_state_change = bool(confirm and authorization_token == CONFIRM_TOKEN)
    if intent_type == "state_changing" and not authorized_state_change:
        agents = sorted({registry[t][0] for t in tools_to_run if t in registry})
        entry = {
            "audit_id": entry_id,
            "timestamp_utc": timestamp,
            "query": query,
            "selected_agents": agents,
            "authorization_status": "pending_confirmation",
            "status": "pending_confirmation",
            "executed": False,
            "tool_trace": [],
            "concise_result": "Awaiting explicit user confirmation & backend authorization token.",
            "llm_mode": "safety_guard",
        }
        _append_audit_entry(entry)
        return {
            **entry,
            "confirmation_required": True,
            "execution_timeline": [],
            "rag_sources": rag_sources,
            "report_preview": None,
            "retrieved_measurements": {},
            "synthesized_explanation": (
                "Authorization Required: Running an isolated experiment requires explicit user confirmation "
                "and backend authorization. No models or experiment records were modified."
            ),
            "disclaimer": DISCLAIMER,
        }

    models_ready = _has_matching_trained_models(assets)
    has_dataset = assets.get("df") is not None
    needs_models = any(t in _MODEL_DEPENDENT_TOOLS for t in tools_to_run)
    if needs_models and not models_ready:
        reason = (
            f"Active dataset '{assets.get('dataset_name')}' ({assets.get('dataset_id')}) is loaded, "
            "but its models (Logistic Regression, Random Forest, SVM) have not been trained yet."
            if has_dataset
            else "No active dataset is loaded. Load a dataset and train models in Overview or Dataset Explorer first."
        )
        if all(t in _MODEL_DEPENDENT_TOOLS for t in tools_to_run):
            agents = []
            pre_trace = []
            for t in tools_to_run:
                if t in registry:
                    ag, perm, _ = registry[t]
                    if ag not in agents:
                        agents.append(ag)
                    pre_trace.append({
                        "agent": ag,
                        "tool": t,
                        "permission": perm,
                        "status": "training_required",
                        "duration_ms": 0.0,
                        "error": reason,
                    })
            pre_status = "training_required" if has_dataset else "failed"
            entry = {
                "audit_id": entry_id,
                "timestamp_utc": timestamp,
                "query": query,
                "selected_agents": agents,
                "authorization_status": "authorized_read_only",
                "status": pre_status,
                "executed": False,
                "tool_trace": pre_trace,
                "concise_result": f"Training required before executing {len(pre_trace)} model-dependent tools.",
                "llm_mode": "pre_execution_check",
            }
            _append_audit_entry(entry)
            return {
                **entry,
                "training_required": True,
                "dataset_loaded": has_dataset,
                "dataset_id": assets.get("dataset_id"),
                "dataset_name": assets.get("dataset_name"),
                "confirmation_required": False,
                "execution_timeline": _build_execution_timeline(tools_to_run, registry, pre_trace),
                "rag_sources": rag_sources,
                "report_preview": None,
                "retrieved_measurements": {},
                "synthesized_explanation": f"Training Required: {reason} Click 'Train Models Now' to train all 3 models and re-run this comparison.",
                "disclaimer": DISCLAIMER,
            }

    tool_trace: list[dict] = []
    tool_outputs: dict[str, Any] = {}
    failed_tools: list[str] = []
    selected_agents: list[str] = []

    for tool_name in tools_to_run:
        if tool_name not in registry:
            failed_tools.append(tool_name)
            tool_outputs[tool_name] = {"error": f"Tool '{tool_name}' is not registered."}
            tool_trace.append({
                "agent": "Unknown",
                "tool": tool_name,
                "permission": "unknown",
                "status": "unavailable",
                "duration_ms": 0.0,
                "error": f"Tool '{tool_name}' is not registered.",
            })
            continue

        agent_name, permission, fn = registry[tool_name]
        if agent_name not in selected_agents:
            selected_agents.append(agent_name)

        if permission == "state_changing" and not authorized_state_change:
            failed_tools.append(tool_name)
            tool_outputs[tool_name] = {"error": "Unauthorized state-changing tool call blocked."}
            tool_trace.append({
                "agent": agent_name,
                "tool": tool_name,
                "permission": permission,
                "status": "blocked",
                "duration_ms": 0.0,
                "error": "Unauthorized state-changing tool call blocked.",
            })
            continue

        if tool_name in _MODEL_DEPENDENT_TOOLS and not models_ready:
            msg = (
                f"Active dataset '{assets.get('dataset_name')}' ({assets.get('dataset_id')}) requires model training first."
                if has_dataset
                else "No active dataset is loaded. Load and train a dataset first."
            )
            failed_tools.append(tool_name)
            tool_outputs[tool_name] = {"error": msg}
            tool_trace.append({
                "agent": agent_name,
                "tool": tool_name,
                "permission": permission,
                "status": "training_required",
                "duration_ms": 0.0,
                "error": msg,
            })
            continue

        # Pass verified best model from Model Evaluation Agent to Explainability Agent when available
        kwargs: dict[str, Any] = {}
        if tool_name == "explain_individual_prediction" and "compare_models" in tool_outputs:
            best = tool_outputs["compare_models"].get("best_by_roc_auc")
            if best:
                kwargs["model_name"] = best

        t0 = time.perf_counter()
        try:
            out = _invoke_with_timeout(fn, assets, kwargs, timeout_seconds)
            if not isinstance(out, dict) or "error" in out:
                raise ValueError(out.get("error", "Invalid tool output") if isinstance(out, dict) else "Invalid tool output")
            t_status = "ok"
        except FuturesTimeoutError:
            out = {"error": f"Tool '{tool_name}' timed out after {timeout_seconds}s."}
            t_status = "timeout"
            failed_tools.append(tool_name)
        except Exception as exc:
            out = {"error": str(exc)}
            t_status = "error"
            failed_tools.append(tool_name)

        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace_entry: dict[str, Any] = {
            "agent": agent_name,
            "tool": tool_name,
            "permission": permission,
            "status": t_status,
            "duration_ms": dur_ms,
        }
        if t_status != "ok" and "error" in out:
            trace_entry["error"] = out["error"]
        tool_trace.append(trace_entry)
        tool_outputs[tool_name] = out

    if len(failed_tools) == len(tools_to_run):
        overall_status = "failed"
    elif failed_tools:
        overall_status = "partial_failure"
    else:
        overall_status = "completed"

    auth_status = "authorized_confirmed" if intent_type == "state_changing" else "authorized_read_only"
    execution_timeline = _build_execution_timeline(tools_to_run, registry, tool_trace)
    report_preview = (
        tool_outputs["generate_structured_report"]
        if "generate_structured_report" in tool_outputs and "error" not in tool_outputs["generate_structured_report"]
        else None
    )

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    llm_mode = "deterministic_tool_grounded_fallback"
    explanation = _deterministic_synthesis(query, tool_outputs, failed_tools, rag_sources)

    if api_key and overall_status != "failed":
        try:
            import httpx
            model_id = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            resp = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model_id,
                    "temperature": 0.1,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are DiaPredict's research assistant. Summarize ONLY the provided "
                                "verified tool measurements and RAG sources. Never invent metrics or citations, "
                                "never claim causation, and never give medical advice."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Query: {query}\n\nRAG Sources:\n{json.dumps(rag_sources)}\n\nTool Results:\n{json.dumps(tool_outputs)}",
                        },
                    ],
                },
                timeout=15.0,
            )
            if resp.status_code == 200:
                explanation = resp.json()["choices"][0]["message"]["content"]
                llm_mode = f"openai:{model_id}"
        except Exception:
            pass

    concise = f"{len(tools_to_run) - len(failed_tools)}/{len(tools_to_run)} tools succeeded ({overall_status})."
    follow_ups: list[str] = []
    if "Dataset Analysis Agent" in selected_agents:
        follow_ups.append("Compare all three ML models on the active dataset.")
    if "Model Evaluation Agent" in selected_agents:
        follow_ups.append("Explain an individual patient prediction and what-if sensitivity.")
    if "Explainability Agent" in selected_agents:
        follow_ups.append("Generate a structured research report of the latest experiment.")
    if "Computer Vision Research Agent" in selected_agents:
        follow_ups.append("Compare historical experiments and suggest next experiments.")
    if not follow_ups:
        follow_ups = ["Compare all three ML models.", "Check missing values, invalid zeros, and outliers in my dataset."]

    entry = {
        "audit_id": entry_id,
        "timestamp_utc": timestamp,
        "query": query,
        "selected_agents": selected_agents,
        "authorization_status": auth_status,
        "status": overall_status,
        "executed": True,
        "tool_trace": tool_trace,
        "concise_result": concise,
        "llm_mode": llm_mode,
    }
    _append_audit_entry(entry)

    return {
        **entry,
        "training_required": bool(needs_models and not models_ready),
        "dataset_loaded": has_dataset,
        "dataset_id": assets.get("dataset_id"),
        "dataset_name": assets.get("dataset_name"),
        "confirmation_required": False,
        "execution_timeline": execution_timeline,
        "rag_sources": rag_sources,
        "report_preview": report_preview,
        "follow_up_questions": follow_ups[:3],
        "retrieved_measurements": tool_outputs,
        "synthesized_explanation": explanation,
        "disclaimer": DISCLAIMER,
    }
