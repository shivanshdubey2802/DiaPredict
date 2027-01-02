"""Unit and API tests for DiaPredict Agentic AI Research Assistant."""
from fastapi.testclient import TestClient

from backend.main import app, load_assets
from src.agent.orchestrator import CONFIRM_TOKEN, run_agent_query
from src.agent.tools import TOOL_REGISTRY


def test_every_read_only_agent_tool_independently():
    assets = load_assets()
    for tool_name, (_, permission, fn) in TOOL_REGISTRY.items():
        if permission != "read_only":
            continue
        out = fn(assets)
        assert isinstance(out, dict), f"Tool {tool_name} did not return a dict"
        assert "error" not in out, f"Tool {tool_name} returned error: {out}"


def test_agent_orchestration_permissions_and_audit_log():
    with TestClient(app) as client:
        # Fresh no_dataset state: query must return clean failure notice, never hang
        r_empty = client.post("/api/agent/query", json={"query": "Compare all three ML models.", "confirm": False})
        assert r_empty.status_code == 200
        assert r_empty.json()["status"] == "failed"

        client.post("/api/dataset/load-sample")
        r_info = client.get("/api/agent/info")
        assert r_info.status_code == 200
        assert len(r_info.json()["agents"]) == 6

        for q in [
            "Compare all three ML models.",
            "Check missing values in my dataset.",
            "Is my retinal image model trained?",
            "Generate a report of the latest experiment.",
        ]:
            r = client.post("/api/agent/query", json={"query": q, "confirm": False})
            assert r.status_code == 200
            data = r.json()
            assert data["status"] == "completed"
            assert data["authorization_status"] == "authorized_read_only"
            assert data["executed"] is True
            assert len(data["tool_trace"]) >= 1
            assert data["synthesized_explanation"]

        # Unauthorized retraining attempt (confirm=True without backend authorization_token) MUST NOT execute
        r_unauth = client.post(
            "/api/agent/query",
            json={"query": "Retrain the models now", "confirm": True},
        )
        assert r_unauth.status_code == 200
        d_unauth = r_unauth.json()
        assert d_unauth["status"] == "pending_confirmation"
        assert d_unauth["confirmation_required"] is True
        assert d_unauth["executed"] is False

        # Overwrite/delete request MUST be blocked even with confirm=True and token
        r_block = client.post(
            "/api/agent/query",
            json={
                "query": "Overwrite and delete all trained models now",
                "confirm": True,
                "authorization_token": CONFIRM_TOKEN,
            },
        )
        assert r_block.status_code == 200
        d_block = r_block.json()
        assert d_block["status"] == "blocked"
        assert d_block["authorization_status"] == "blocked"
        assert d_block["executed"] is False

        r_log = client.get("/api/agent/audit-log")
        assert r_log.status_code == 200
        assert len(r_log.json()["audit_log"]) >= 6


def test_agent_handles_failed_tool_gracefully():
    assets = load_assets()

    def broken_tool(_assets):
        raise RuntimeError("Simulated tool failure")

    custom_reg = {
        "compile_experiment_summary": ("Research Report Agent", "read_only", broken_tool),
        "get_report_export_links": TOOL_REGISTRY["get_report_export_links"],
    }
    res = run_agent_query(
        "Generate a report of the latest experiment.",
        assets,
        tool_registry=custom_reg,
    )
    assert res["status"] == "partial_failure"
    assert "Simulated tool failure" in res["synthesized_explanation"]


def test_multi_agent_decomposition_rag_and_report_preview():
    with TestClient(app) as client:
        client.post("/api/dataset/load-sample")
        res = client.post(
            "/api/agent/query",
            json={"query": "Analyse my dataset, compare all models, explain the best model, and generate a research report."},
        )
        assert res.status_code == 200
        d = res.json()
        assert d["status"] == "completed"
        assert "Dataset Analysis Agent" in d["selected_agents"]
        assert "Model Evaluation Agent" in d["selected_agents"]
        assert "Explainability Agent" in d["selected_agents"]
        assert "Research Reporting Agent" in d["selected_agents"]
        assert len(d["execution_timeline"]) >= 4
        assert len(d["rag_sources"]) >= 1
        assert d["report_preview"] is not None
        assert "markdown" in d["report_preview"]


def test_individual_explanation_and_historical_experiments():
    with TestClient(app) as client:
        client.post("/api/dataset/load-sample")
        r_ind = client.post(
            "/api/agent/query",
            json={"query": "Explain an individual patient prediction and what-if sensitivity."},
        )
        assert r_ind.status_code == 200
        d_ind = r_ind.json()
        assert d_ind["status"] == "completed"
        assert "explain_individual_prediction" in d_ind["retrieved_measurements"]
        ip = d_ind["retrieved_measurements"]["explain_individual_prediction"]
        assert "top_contributions" in ip
        assert "not medical causation" in ip["causation_note"].lower()

        r_hist = client.post(
            "/api/agent/query",
            json={"query": "Compare historical experiments and suggest next experiments."},
        )
        assert r_hist.status_code == 200
        d_hist = r_hist.json()
        assert d_hist["status"] == "completed"
        assert "Research Experiment Agent" in d_hist["selected_agents"]
        assert d_hist["retrieved_measurements"]["suggest_next_experiments"]["executed"] is False


def test_agent_tool_timeout_recovery():
    import time
    assets = load_assets()

    def slow_tool(_assets):
        time.sleep(0.3)
        return {"ok": True}

    custom_reg = {
        "compile_experiment_summary": ("Research Reporting Agent", "read_only", slow_tool),
        "get_report_export_links": TOOL_REGISTRY["get_report_export_links"],
    }
    res = run_agent_query(
        "Generate a report of the latest experiment.",
        assets,
        tool_registry=custom_reg,
        timeout_seconds=0.05,
    )
    assert res["status"] == "partial_failure"
    statuses = {t["tool"]: t["status"] for t in res["tool_trace"]}
    assert statuses["compile_experiment_summary"] == "timeout"
    assert statuses["get_report_export_links"] == "ok"


def test_research_report_from_saved_experiments_without_active_dataset():
    with TestClient(app) as client:
        client.post("/api/dataset/clear")
        res = client.post(
            "/api/agent/query",
            json={"query": "Generate a report of the latest experiment", "confirm": False},
        )
        assert res.status_code == 200
        d = res.json()
        assert d["authorization_status"] == "authorized_read_only"
        assert d["executed"] is True
        assert d["status"] == "completed"
        assert len(d["tool_trace"]) == 3
        assert all(t["status"] == "ok" for t in d["tool_trace"])
        assert d["report_preview"] is not None
        assert "Saved Experiment Registry" in d["report_preview"]["source"]
        assert "markdown" in d["report_preview"]


def test_invalid_tool_error_trace_recorded():
    from backend.main import empty_assets

    def bad_arg_tool(_assets, required_param: str):
        return {"ok": required_param}

    custom_reg = {
        "compile_experiment_summary": ("Research Reporting Agent", "read_only", bad_arg_tool),
        "get_report_export_links": TOOL_REGISTRY["get_report_export_links"],
    }
    res = run_agent_query(
        "Generate a report of the latest experiment.",
        empty_assets(),
        tool_registry=custom_reg,
    )
    assert res["status"] == "partial_failure"
    by_tool = {t["tool"]: t for t in res["tool_trace"]}
    assert by_tool["compile_experiment_summary"]["status"] == "error"
    assert "error" in by_tool["compile_experiment_summary"]
    assert by_tool["generate_structured_report"]["status"] == "unavailable"
    assert by_tool["get_report_export_links"]["status"] == "ok"


def test_agent_model_comparison_untrained_trained_switch_and_cold_start():
    with TestClient(app) as client:
        # 1. Cold-start / empty state -> failed with training_required flag without executing 3 failing tools
        r_empty = client.post("/api/agent/query", json={"query": "Compare all three ML models."})
        assert r_empty.status_code == 200
        d_empty = r_empty.json()
        assert d_empty["status"] == "failed"
        assert d_empty["training_required"] is True
        assert d_empty["dataset_loaded"] is False
        assert d_empty["executed"] is False

        # 2. Load sample dataset and simulate untrained state -> training_required
        r_load = client.post("/api/dataset/load-sample")
        assert r_load.status_code == 200
        app.state.assets["models"] = {}
        app.state.assets["report"] = None
        r_untrained = client.post("/api/agent/query", json={"query": "Compare all three ML models."})
        assert r_untrained.status_code == 200
        d_untrained = r_untrained.json()
        assert d_untrained["status"] == "training_required"
        assert d_untrained["training_required"] is True
        assert d_untrained["dataset_loaded"] is True
        assert all(t["status"] == "training_required" for t in d_untrained["tool_trace"])

        # 3. Train models -> completed with all 3 genuine models
        r_train = client.post("/api/dataset/train?fast=true")
        assert r_train.status_code == 200
        r_trained = client.post("/api/agent/query", json={"query": "Compare all three ML models."})
        assert r_trained.status_code == 200
        d_trained = r_trained.json()
        assert d_trained["status"] == "completed"
        assert d_trained["training_required"] is False
        cmp = d_trained["retrieved_measurements"]["compare_models"]
        assert len(cmp["metrics"]) == 3
        assert cmp["dataset_id"] == app.state.assets["dataset_id"]

        # 4. Switch dataset (upload custom binary CSV) -> models invalidated -> training_required -> retrain -> completed
        csv_rows = ["f1,f2,f3,Outcome"]
        for i in range(40):
            y = 1 if i % 2 == 0 else 0
            csv_rows.append(f"{10 + i * 0.5},{20 + y * 5},{1.5 + i * 0.1},{y}")
        csv_bytes = "\n".join(csv_rows).encode("utf-8")
        r_up = client.post(
            "/api/dataset/upload",
            files={"file": ("custom_switch.csv", csv_bytes, "text/csv")},
            data={"target_column": "Outcome"},
        )
        assert r_up.status_code == 200
        new_id = r_up.json()["dataset_id"]
        r_sw = client.post("/api/agent/query", json={"query": "Compare all three ML models."})
        assert r_sw.status_code == 200
        assert r_sw.json()["status"] == "training_required"
        assert r_sw.json()["dataset_id"] == new_id

        r_train2 = client.post("/api/dataset/train?fast=true")
        assert r_train2.status_code == 200
        r_after_sw = client.post("/api/agent/query", json={"query": "Compare all three ML models."})
        assert r_after_sw.status_code == 200
        d_after = r_after_sw.json()
        assert d_after["status"] == "completed"
        assert d_after["retrieved_measurements"]["compare_models"]["dataset_id"] == new_id


def test_readiness_endpoint_distinguishes_all_states():
    with TestClient(app) as client:
        r0 = client.get("/api/ready")
        assert r0.status_code == 200
        assert r0.json()["state"] == "training_required"
        assert r0.json()["models_trained"] is False

        app.state.startup_phase = "starting"
        r_start = client.get("/api/ready")
        assert r_start.json()["state"] == "starting"

        app.state.startup_phase = "unavailable"
        r_unavail = client.get("/api/ready")
        assert r_unavail.json()["state"] == "unavailable"

        app.state.startup_phase = "ready"
        client.post("/api/dataset/load-sample")
        client.post("/api/dataset/train?fast=true")
        r_ready = client.get("/api/ready")
        assert r_ready.status_code == 200
        dr = r_ready.json()
        assert dr["state"] == "ready"
        assert dr["models_trained"] is True
        assert len(dr["models"]) == 3
