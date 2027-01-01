"""FastAPI endpoint and research-module tests for DiaPredict."""
import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        # Fresh startup must NOT preload any dataset automatically
        assert c.get("/api/dataset/status").json()["status"] == "no_dataset"
        assert c.get("/api/overview").json()["status"] == "no_dataset"
        assert c.get("/api/dataset/explorer").json()["status"] == "no_dataset"
        # Load sample Pima dataset for endpoint verification
        assert c.post("/api/dataset/load-sample").json()["status"] == "trained"
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert len(data["models"]) == 3
    assert data["n_records"] == 768


def test_overview(client):
    r = client.get("/api/overview")
    assert r.status_code == 200
    data = r.json()
    assert data["dataset"]["total"] == 768
    assert data["dataset"]["n_train"] == 614
    assert data["dataset"]["n_test"] == 154
    assert "must not be used for diagnosis" in data["disclaimer"].lower()
    assert len(data["models"]) == 3


def test_dataset_explorer_and_filtering(client):
    r = client.get("/api/dataset/explorer?feature=Glucose&outcome=1&limit=10&offset=0")
    assert r.status_code == 200
    data = r.json()
    assert data["quality"]["n_rows"] == 768
    assert len(data["preview"]["rows"]) == 10
    assert all(row["Outcome"] == 1 for row in data["preview"]["rows"])


def test_analytics(client):
    r = client.get("/api/analytics")
    assert r.status_code == 200
    data = r.json()
    assert data["summary"]["total"] == 768
    assert len(data["age_groups"]) >= 4
    assert len(data["correlation_with_outcome"]) == 8


def test_model_evaluate_threshold_and_research_metrics(client):
    r_low = client.get("/api/models/evaluate?threshold=0.3")
    r_high = client.get("/api/models/evaluate?threshold=0.7")
    assert r_low.status_code == 200 and r_high.status_code == 200
    d_low, d_high = r_low.json(), r_high.json()
    assert "calibration" in d_low
    assert "fairness" in d_low
    assert "robustness" in d_low
    for m_name, cal in d_low["calibration"]["models"].items():
        assert 0.0 <= cal["brier_score"] <= 1.0
        assert len(cal["bins"]) > 0
    # Lower threshold should have >= recall than higher threshold for Logistic Regression
    lr_low = next(m for m in d_low["models"] if m["model"] == "Logistic Regression")
    lr_high = next(m for m in d_high["models"] if m["model"] == "Logistic Regression")
    assert lr_low["recall"] >= lr_high["recall"]


def test_predict_endpoint_valid_and_invalid(client):
    payload = {
        "patient": {
            "Pregnancies": 2,
            "Glucose": 140,
            "BloodPressure": 80,
            "SkinThickness": None,
            "Insulin": 0,
            "BMI": 32.5,
            "DiabetesPedigreeFunction": 0.5,
            "Age": 45,
        },
        "model_name": "Random Forest",
        "threshold": 0.5,
    }
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert 0.0 <= data["probability"] <= 1.0
    assert len(data["all_models"]) == 3
    assert len(data["local_explanation"]["contributions"]) == 8
    # Exact Shapley additivity check: sum(phi) == prediction - base_value
    phi_sum = sum(c["shapley_value"] for c in data["local_explanation"]["contributions"])
    diff = data["local_explanation"]["prediction"] - data["local_explanation"]["base_value"]
    assert phi_sum == pytest.approx(diff, abs=1e-6)

    # Invalid input should return 422
    bad_payload = {
        "patient": {**payload["patient"], "Glucose": -10, "Age": 300},
        "model_name": "Random Forest",
        "threshold": 0.5,
    }
    r_bad = client.post("/api/predict", json=bad_payload)
    assert r_bad.status_code == 422


def test_explainability_global_and_local(client):
    r_glob = client.get("/api/explainability/global?model_name=Random+Forest&n_repeats=10")
    assert r_glob.status_code == 200
    assert len(r_glob.json()["selected_importance"]) == 8
    r_glob2 = client.get("/api/explainability/global?model_name=Logistic+Regression&n_repeats=10")
    assert r_glob2.status_code == 200
    assert r_glob2.json()["cached"] is True

    r_recs = client.get("/api/explainability/test-records?limit=10")
    assert r_recs.status_code == 200
    assert r_recs.json()["n_total_test"] == 154
    assert len(r_recs.json()["records"]) == 10

    r_loc = client.post(
        "/api/explainability/local",
        json={
            "patient": {
                "Pregnancies": 2,
                "Glucose": 140,
                "BloodPressure": 80,
                "SkinThickness": 30,
                "Insulin": 120,
                "BMI": 32.5,
                "DiabetesPedigreeFunction": 0.5,
                "Age": 45,
            },
            "model_name": "Logistic Regression",
            "threshold": 0.5,
            "what_if_feature": "Glucose",
            "n_points": 20,
        },
    )
    assert r_loc.status_code == 200
    d_loc = r_loc.json()
    assert len(d_loc["local_effects"]) == 8
    assert len(d_loc["what_if"]["points"]) == 20


def test_model_card_and_exports(client):
    r_mc = client.get("/api/model-card")
    assert r_mc.status_code == 200
    assert "out_of_scope_use" in r_mc.json()

    r_csv = client.get("/api/report/export?format=csv")
    assert r_csv.status_code == 200
    assert "DiaPredict Research & Experiment Report" in r_csv.text

    r_pdf = client.get("/api/report/export?format=pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF")


def test_robustness_endpoints(client):
    r = client.get("/api/robustness?threshold=0.5&n_seeds=3&noise_levels=0.0,0.2&missing_rates=0.0,0.2")
    assert r.status_code == 200
    data = r.json()
    assert data["metadata"]["seeds"] == [42, 43, 44]
    assert data["metadata"]["n_test"] == 154
    assert "Random Forest" in data["baseline"]
    assert data["noise"]["levels"][0]["noise_level"] == 0.0
    for m_res in data["noise"]["levels"][0]["models"].values():
        assert m_res["prediction_stability"] == 1.0
        assert "std" in m_res
    assert data["missingness"]["levels"][0]["missing_rate"] == 0.0

    r_csv = client.get("/api/robustness/export?format=csv&n_seeds=2")
    assert r_csv.status_code == 200
    assert "DiaPredict Simulated Robustness Experiment Export" in r_csv.text

    r_json = client.get("/api/robustness/export?format=json&n_seeds=2")
    assert r_json.status_code == 200
    assert "metadata" in r_json.json()


def test_efficiency_endpoint(client):
    r = client.get("/api/efficiency?warmup_runs=3&single_runs=15&batch_runs=10")
    assert r.status_code == 200
    data = r.json()
    assert data["warmup_runs"] == 3
    assert data["single_runs"] == 15
    assert data["batch_runs"] == 10
    assert data["batch_size"] == 154
    assert "unavailable" in data["energy_consumption"].lower()
    assert len(data["models"]) == 3
    for row in data["models"]:
        assert row["serialized_size_kb"] > 0
        assert row["preprocessor_size_kb"] > 0
        assert row["estimator_only_size_kb"] > 0
        assert row["single_latency_median_ms"] > 0
        assert row["single_latency_p95_ms"] >= row["single_latency_median_ms"]
        assert row["single_preprocess_median_ms"] > 0
        assert row["single_estimator_median_ms"] > 0
        expected_tp = 154.0 / (row["batch_latency_median_ms"] / 1000.0)
        assert row["throughput_samples_per_sec"] == pytest.approx(expected_tp, rel=0.05)
        assert row["peak_traced_memory_kb"] > 0
        assert row["process_rss_mb"] > 0

    r_csv = client.get("/api/efficiency/export?format=csv&warmup_runs=3&single_runs=15&batch_runs=10")
    assert r_csv.status_code == 200
    assert "DiaPredict Model Efficiency Benchmark" in r_csv.text

    r_json = client.get("/api/efficiency/export?format=json&warmup_runs=3&single_runs=15&batch_runs=10")
    assert r_json.status_code == 200
    assert "benchmark_timestamp_utc" in r_json.json()


def test_uncertainty_endpoint(client):
    r = client.get("/api/explainability/uncertainty?band=0.10")
    assert r.status_code == 200
    data = r.json()
    assert len(data["uncertainty"]["probability_histogram"]) == 10
    assert "Random Forest" in data["uncertainty"]["models"]


def test_experiments_and_reproducibility_verify(client):
    from urllib.parse import quote
    mc = client.get("/api/model-card").json()
    r = client.get("/api/experiments")
    assert r.status_code == 200
    all_exps = r.json()["experiments"]
    exps = [e for e in all_exps if e.get("experiment_id") == mc.get("experiment_id")] or all_exps
    assert len(exps) >= 1
    exp_id = exps[0]["experiment_id"]
    q_id = quote(exp_id, safe="")
    assert "preprocessing_version" in exps[0]
    assert "artifact_references" in exps[0]

    r_ver = client.post(f"/api/experiments/verify?experiment_id={q_id}")
    assert r_ver.status_code == 200
    ver = r_ver.json()
    assert ver["dataset_hash_match"] is True
    assert ver["env_match"] is True
    assert ver["all_reproducible"] is True
    for chk in ver["checks"]:
        assert chk["reproduced"] is True
        assert chk["max_abs_prob_diff"] < 1e-12

    r_cmp = client.get(f"/api/experiments/compare?exp_a={q_id}&exp_b={q_id}")
    assert r_cmp.status_code == 200
    assert len(r_cmp.json()["models"]) == 3
    assert r_cmp.json()["models"][0]["delta_b_minus_a"]["roc_auc"] == 0.0

    r_cmp_csv = client.get(f"/api/experiments/compare/export?exp_a={q_id}&exp_b={q_id}&format=csv")
    assert r_cmp_csv.status_code == 200
    assert "DiaPredict Experiment Comparison" in r_cmp_csv.text

    r_exp = client.get(f"/api/experiments/export?format=csv&experiment_id={q_id}")
    assert r_exp.status_code == 200
    assert exp_id in r_exp.text


def test_experiment_registry_isolated_save_compare_and_mismatch(tmp_path):
    from src.experiments import compare_experiments, load_experiments, run_logged_experiment, verify_reproducibility
    from src.predict import load_all_models

    rec_a = run_logged_experiment(seed=42, fast_mode=True, confirm_overwrite=False, models_dir=tmp_path)
    rec_b = run_logged_experiment(seed=43, fast_mode=True, confirm_overwrite=False, models_dir=tmp_path)
    loaded = load_experiments(tmp_path)
    assert len(loaded) == 2

    comp = compare_experiments(rec_a["experiment_id"], rec_b["experiment_id"], models_dir=tmp_path)
    assert comp["same_seed"] is False
    assert len(comp["models"]) == 3

    # Tamper with dataset hash in registry -> reproducibility verification MUST fail
    import json
    exp_file = tmp_path / "experiments.json"
    recs = json.loads(exp_file.read_text(encoding="utf-8"))
    recs[0]["dataset_sha256"] = "0" * 64
    exp_file.write_text(json.dumps(recs), encoding="utf-8")

    ver_fail = verify_reproducibility({}, experiment_id=recs[0]["experiment_id"], models_dir=tmp_path)
    assert ver_fail["dataset_hash_match"] is False
    assert ver_fail["all_reproducible"] is False


def test_drift_baseline_and_upload_validation(client):
    r_base = client.get("/api/drift/baseline")
    assert r_base.status_code == 200
    assert len(r_base.json()["features"]) == 8

    valid_csv = (
        "Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age\n"
        "2,140,80,30,120,32.5,0.5,45\n"
        "1,95,70,22,85,26.1,0.2,28\n"
        "4,160,88,35,180,35.0,0.8,52\n"
        "0,110,72,25,100,28.4,0.3,31\n"
        "3,130,78,28,110,30.2,0.4,39\n"
    ).encode("utf-8")
    r_ok = client.post(
        "/api/drift/analyze",
        files={"comparison_file": ("comp.csv", valid_csv, "text/csv")},
    )
    assert r_ok.status_code == 200
    assert len(r_ok.json()["features"]) == 8

    bad_csv = b"Pregnancies,Glucose\n1,120\n"
    r_bad = client.post(
        "/api/drift/analyze",
        files={"comparison_file": ("bad.csv", bad_csv, "text/csv")},
    )
    assert r_bad.status_code == 422

    # Invalid PSI threshold ordering rejected
    r_bad_thr = client.get("/api/drift/baseline?psi_moderate=0.3&psi_significant=0.2")
    assert r_bad_thr.status_code == 422

    # Drift CSV & JSON exports
    r_csv = client.get("/api/drift/export?format=csv")
    assert r_csv.status_code == 200
    assert "DiaPredict Covariate Drift Report" in r_csv.text

    r_json = client.get("/api/drift/export?format=json")
    assert r_json.status_code == 200
    assert "thresholds" in r_json.json()


def test_drift_constant_column_and_insufficient_samples():
    import pandas as pd
    from src.drift import analyze_drift

    # 3 rows -> insufficient samples for PSI & KS
    small_ref = pd.DataFrame([
        {"Pregnancies": 1, "Glucose": 100, "BloodPressure": 70, "SkinThickness": 20, "Insulin": 80, "BMI": 25.0, "DiabetesPedigreeFunction": 0.3, "Age": 30},
        {"Pregnancies": 2, "Glucose": 110, "BloodPressure": 72, "SkinThickness": 22, "Insulin": 90, "BMI": 26.0, "DiabetesPedigreeFunction": 0.4, "Age": 35},
        {"Pregnancies": 3, "Glucose": 120, "BloodPressure": 74, "SkinThickness": 24, "Insulin": 100, "BMI": 27.0, "DiabetesPedigreeFunction": 0.5, "Age": 40},
    ])
    res_small = analyze_drift(small_ref, small_ref)
    for f in res_small["features"]:
        assert f["psi"] is None
        assert f["psi_status"] == "insufficient_samples"
        assert f["ks_statistic"] is None

    # 10 identical rows -> constant_reference
    const_ref = pd.concat([small_ref.iloc[[0]]] * 10, ignore_index=True)
    res_const = analyze_drift(const_ref, const_ref)
    for f in res_const["features"]:
        assert f["psi"] is None
        assert f["psi_status"] == "constant_reference"


def test_model_card_and_research_profile_consistency_and_exports(client):
    mc_res = client.get("/api/model-card")
    assert mc_res.status_code == 200
    mc = mc_res.json()

    exp_res = client.get("/api/experiments")
    assert exp_res.status_code == 200
    experiments = exp_res.json()["experiments"]
    matching = [e for e in experiments if e.get("experiment_id") == mc.get("experiment_id")]
    assert len(matching) >= 1
    latest_exp = matching[0]

    assert mc["experiment_id"] == latest_exp["experiment_id"]
    assert len(mc["feature_descriptions"]) == 8
    assert mc["preprocessing_details"]["preprocessing_version"] == latest_exp["preprocessing_version"]
    for model_name, metrics in mc["performance_metrics"].items():
        assert abs(metrics["roc_auc"] - latest_exp["models"][model_name]["test_metrics"]["roc_auc"]) < 1e-4

    rp_res = client.get("/api/research-profile")
    assert rp_res.status_code == 200
    rp = rp_res.json()
    assert rp["experiment_id"] == latest_exp["experiment_id"]
    assert rp["analyses"]["calibration"]["evidence_type"] == "measured"
    assert rp["analyses"]["robustness"]["evidence_type"] == "simulated"
    assert rp["analyses"]["efficiency"]["evidence_type"] == "measured"
    assert rp["analyses"]["drift_baseline"]["evidence_type"] == "measured"
    assert rp["analyses"]["vision_lab"]["evidence_type"] in {"pending", "ready"}
    for model_name, m in rp["models"].items():
        assert abs(m["test_metrics"]["roc_auc"] - latest_exp["models"][model_name]["test_metrics"]["roc_auc"]) < 1e-4

    # JSON & PDF exports
    for path in ("/api/model-card/export", "/api/research-profile/export"):
        rj = client.get(f"{path}?format=json")
        assert rj.status_code == 200
        assert rj.json()["experiment_id"] == latest_exp["experiment_id"]

        rp_pdf = client.get(f"{path}?format=pdf")
        assert rp_pdf.status_code == 200
        assert rp_pdf.content.startswith(b"%PDF")


def test_dynamic_dataset_lifecycle_and_overview_sync(client):
    try:
        # 0. Built-in Pima dataset class_distribution & source_type
        ov_pima = client.get("/api/overview").json()
        assert ov_pima["dataset"]["source_type"] == "Built-in"
        assert ov_pima["quality"]["invalid_zero_total"] > 0
        assert "preprocessing" in ov_pima and "split" in ov_pima
        cd_pima = {c["class_value"]: c for c in ov_pima["dataset"]["class_distribution"]}
        assert cd_pima[0]["label"] == "No diabetes (0)" and cd_pima[0]["count"] == 500 and cd_pima[0]["pct"] == 65.1
        assert cd_pima[1]["label"] == "Diabetes (1)" and cd_pima[1]["count"] == 268 and cd_pima[1]["pct"] == 34.9

        # 1. Clear dataset -> no_dataset state
        r_clear = client.post("/api/dataset/clear")
        assert r_clear.status_code == 200
        assert r_clear.json()["status"] == "no_dataset"

        ov0 = client.get("/api/overview").json()
        assert ov0["status"] == "no_dataset"
        assert ov0["dataset"] is None
        assert ov0["models"] == []
        assert client.get("/api/models/evaluate?threshold=0.5").status_code == 409

        # 2. Invalid CSV uploads (duplicate columns, empty, single-class, missing target) -> 422
        for bad_name, bad_csv in [
            ("dup.csv", "a,a,Outcome\n1,2,0\n"),
            ("empty.csv", ""),
            ("single.csv", "a,Outcome\n" + "\n".join(f"{i},1" for i in range(25))),
            ("notarget.csv", "a,b\n1,2\n"),
        ]:
            r_bad = client.post("/api/dataset/upload", files={"file": (bad_name, bad_csv.encode(), "text/csv")}, data={"target_column": "Outcome"})
            assert r_bad.status_code == 422

        # 3. Upload valid first CSV (30 rows, 3 features, 12 positives / 18 negatives)
        rows1 = ["f1,f2,f3,Outcome"]
        for i in range(30):
            y = 1 if i < 12 else 0
            rows1.append(f"{10 + i * 0.5},{20 + y * 5},{100 - i},{y}")
        csv1 = "\n".join(rows1)
        r_up1 = client.post("/api/dataset/upload", files={"file": ("cohort_one.csv", csv1.encode(), "text/csv")}, data={"target_column": "Outcome"})
        assert r_up1.status_code == 200
        up1 = r_up1.json()
        assert up1["status"] == "training_required"
        assert up1["dataset_name"] == "cohort_one.csv"

        # 4. Overview updates automatically with actual counts & no stale metrics
        ov1 = client.get("/api/overview").json()
        assert ov1["status"] == "training_required"
        assert ov1["trained_at_utc"] is None
        assert ov1["dataset"]["uploaded_at_utc"] is not None
        assert ov1["dataset"]["activated_at_utc"] is not None
        assert ov1["dataset"]["total"] == 30
        assert ov1["dataset"]["positive"] == 12
        assert ov1["dataset"]["negative"] == 18
        assert ov1["dataset"]["positive_pct"] == 40.0
        assert ov1["dataset"]["negative_pct"] == 60.0
        assert ov1["dataset"]["n_features"] == 3
        assert ov1["dataset"]["target"] == "Outcome"
        assert ov1["dataset"]["n_train"] is None
        assert ov1["models"] == []
        assert client.get("/api/models/evaluate?threshold=0.5").status_code == 409

        # 5. Train models on active dataset -> trained state
        r_tr = client.post("/api/dataset/train?fast=true")
        assert r_tr.status_code == 200
        tr = r_tr.json()
        assert tr["status"] == "trained"
        assert tr["n_train"] == 24
        assert tr["n_test"] == 6

        ov2 = client.get("/api/overview").json()
        assert ov2["status"] == "trained"
        assert ov2["trained_at_utc"] is not None
        assert len(ov2["models"]) == 3
        assert ov2["best_model"] in {"Logistic Regression", "Random Forest", "SVM (RBF)"}
        # Evaluation works on newly trained custom models
        ev2 = client.get("/api/models/evaluate?threshold=0.5")
        assert ev2.status_code == 200 and len(ev2.json()["models"]) == 3

        # 6. Upload a second CSV -> old metrics invalidated immediately
        rows2 = ["x1,x2,Label"]
        for i in range(25):
            y = 1 if i < 10 else 0
            rows2.append(f"{i},{i * 2},{y}")
        csv2 = "\n".join(rows2)
        r_up2 = client.post("/api/dataset/upload", files={"file": ("cohort_two.csv", csv2.encode(), "text/csv")}, data={"target_column": "Label"})
        assert r_up2.status_code == 200
        assert r_up2.json()["status"] == "training_required"

        ov3 = client.get("/api/overview").json()
        assert ov3["status"] == "training_required"
        assert ov3["dataset"]["dataset_name"] == "cohort_two.csv"
        assert ov3["dataset"]["source_type"] == "Uploaded"
        assert ov3["dataset"]["uploaded_at_utc"] is not None
        cd3 = {c["class_value"]: c for c in ov3["dataset"]["class_distribution"]}
        assert cd3[0]["label"] == "Label (0)" and cd3[0]["count"] == 15 and cd3[0]["pct"] == 60.0
        assert cd3[1]["label"] == "Label (1)" and cd3[1]["count"] == 10 and cd3[1]["pct"] == 40.0
        assert ov3["dataset"]["total"] == 25
        assert ov3["dataset"]["positive"] == 10
        assert ov3["dataset"]["negative"] == 15
        assert ov3["dataset"]["n_features"] == 2
        assert ov3["dataset"]["target"] == "Label"
        assert ov3["models"] == []
        assert client.get("/api/models/evaluate?threshold=0.5").status_code == 409
    finally:
        # Restore sample Pima dataset & trained models
        r_rest = client.post("/api/dataset/load-sample")
        assert r_rest.status_code == 200
        assert r_rest.json()["status"] == "trained"


def test_model_card_untrained_and_custom_dataset_states(client):
    try:
        # 1. Trained Pima state has cv_methodology.split_strategy
        mc_trained = client.get("/api/model-card").json()
        assert mc_trained["status"] == "trained"
        assert mc_trained["cv_methodology"]["status"] == "trained"
        assert "Stratified" in mc_trained["cv_methodology"]["split_strategy"]
        assert "StratifiedKFold" in mc_trained["cv_methodology"]["cv_method"]
        assert "Evaluated once" in mc_trained["cv_methodology"]["held_out_status"]
        assert mc_trained["evaluation_threshold"] == 0.5
        assert isinstance(mc_trained["version_history"], list) and len(mc_trained["version_history"]) >= 1
        assert any(v["is_active"] for v in mc_trained["version_history"])

        # 2. No dataset state returns valid Model Card with clean training_required cv_methodology
        client.post("/api/dataset/clear")
        mc_none = client.get("/api/model-card")
        assert mc_none.status_code == 200
        d_none = mc_none.json()
        assert d_none["status"] == "no_dataset"
        assert d_none["cv_methodology"]["status"] == "training_required"
        assert d_none["cv_methodology"]["split_strategy"] is None
        assert d_none["performance_metrics"] == {}

        rp_none = client.get("/api/research-profile")
        assert rp_none.status_code == 200
        assert rp_none.json()["status"] == "no_dataset"
        assert rp_none.json()["models"] == {}

        # 3. Newly uploaded CSV (untrained) returns valid Model Card with active features & empty metrics
        csv_custom = "alpha,beta,Outcome\n" + "\n".join(f"{i},{i*2},{i%2}" for i in range(25))
        client.post(
            "/api/dataset/upload",
            files={"file": ("custom_mc.csv", csv_custom.encode(), "text/csv")},
            data={"target_column": "Outcome"},
        )
        mc_up = client.get("/api/model-card")
        assert mc_up.status_code == 200
        d_up = mc_up.json()
        assert d_up["status"] == "training_required"
        assert d_up["training_dataset"]["name"] == "custom_mc.csv"
        assert len(d_up["feature_descriptions"]) == 2
        assert d_up["cv_methodology"]["status"] == "training_required"
        assert d_up["cv_methodology"]["split_strategy"] is None
        assert d_up["performance_metrics"] == {}
    finally:
        client.post("/api/dataset/load-sample")


def test_brfss_dataset_loader_and_group_split(client):
    """POST /api/dataset/load-brfss loads 253,680 CDC BRFSS rows with zero-leakage 70/15/15 group split models."""
    try:
        r = client.post("/api/dataset/load-brfss")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "trained"
        assert data["n_rows"] == 253680
        assert data["n_features"] == 21
        assert data["target"] == "Diabetes_binary"

        ov = client.get("/api/overview")
        assert ov.status_code == 200
        ov_d = ov.json()
        assert ov_d["dataset"]["total"] == 253680
        assert ov_d["dataset"]["negative"] == 218334
        assert ov_d["dataset"]["positive"] == 35346
        assert ov_d["dataset"]["n_train"] == 177574
        assert ov_d["dataset"]["n_test"] == 38053
        assert len(ov_d["models"]) == 3

        mc = client.get("/api/model-card")
        assert mc.status_code == 200
        mc_d = mc.json()
        assert mc_d["status"] == "trained"
        assert len(mc_d["feature_descriptions"]) == 21
    finally:
        client.post("/api/dataset/clear")


def test_dataset_explorer_switch_and_repeated_load_sample(client):
    """Switching from BRFSS to Pima via /api/dataset/load-sample and repeated calls complete cleanly."""
    try:
        r_brfss = client.post("/api/dataset/load-brfss")
        assert r_brfss.status_code == 200
        assert r_brfss.json()["n_rows"] == 253680

        # Invalid upload must fail (422) without overwriting the active BRFSS dataset
        r_bad = client.post(
            "/api/dataset/upload",
            files={"file": ("empty.csv", b"", "text/csv")},
            data={"target_column": "Outcome"},
        )
        assert r_bad.status_code == 422
        assert client.get("/api/overview").json()["dataset"]["total"] == 253680

        # Explicit Load Sample Pima Dataset completes and repeated calls stay idempotent
        for _ in range(2):
            r_pima = client.post("/api/dataset/load-sample")
            assert r_pima.status_code == 200
            d = r_pima.json()
            assert d["n_rows"] == 768
            assert d["target"] == "Outcome"
            assert "Pima" in d["dataset_name"]
    finally:
        client.post("/api/dataset/clear")


def test_csv_upload_valid_custom_target_and_pima_restore(client):
    """Uploading a valid CSV (including UTF-8 BOM + whitespace headers) updates stats and downstream analytics, and Pima restore works."""
    try:
        rows = ["\ufeffGlucose , BMI , Age , Diabetes_Risk "]
        for i in range(30):
            rows.append(f"{95 + i},{22.5 + (i % 8)},{25 + (i % 30)},{1 if i % 3 == 0 else 0}")
        csv_bytes = "\n".join(rows).encode("utf-8")

        r_up = client.post(
            "/api/dataset/upload",
            files={"file": ("custom_cohort.csv", csv_bytes, "text/csv")},
            data={"target_column": "Diabetes_Risk"},
        )
        assert r_up.status_code == 200
        up = r_up.json()
        assert up["n_rows"] == 30
        assert up["n_features"] == 3
        assert up["target"] == "Diabetes_Risk"
        assert up["status"] == "training_required"

        ov = client.get("/api/overview").json()
        assert ov["dataset"]["total"] == 30
        assert ov["dataset"]["positive"] == 10
        assert ov["dataset"]["negative"] == 20

        exp = client.get("/api/dataset/explorer?outcome=all&limit=10&offset=0").json()
        assert exp["quality"]["n_rows"] == 30
        assert exp["dataset_meta"]["target"] == "Diabetes_Risk"
        assert len(exp["descriptive_stats"]) == 4
        assert len(exp["preview"]["rows"]) == 10

        # Health Analytics dynamically supports custom datasets (200), then Pima (200) after load-sample
        ha = client.get("/api/analytics")
        assert ha.status_code == 200
        assert ha.json()["schema_mode"] == "dynamic"
        assert ha.json()["summary"]["total"] == 30

        # Invalid target column returns clear 422 message
        r_bad_target = client.post(
            "/api/dataset/upload",
            files={"file": ("custom_cohort.csv", csv_bytes, "text/csv")},
            data={"target_column": "MissingCol"},
        )
        assert r_bad_target.status_code == 422
        assert "MissingCol" in r_bad_target.json()["detail"]

        # Load sample Pima dataset afterwards
        r_pima = client.post("/api/dataset/load-sample")
        assert r_pima.status_code == 200
        assert r_pima.json()["n_rows"] == 768
        assert client.get("/api/analytics").json()["summary"]["total"] == 768
    finally:
        client.post("/api/dataset/clear")


def test_brfss_compatibility_analytics_drift_and_dynamic_prediction(client):
    """Health Analytics, Data Drift Lab, and Dynamic Prediction work with CDC BRFSS 2015 without mixing Pima models."""
    try:
        r_brfss = client.post("/api/dataset/load-brfss")
        assert r_brfss.status_code == 200

        # 1. Health Analytics adapts dynamically to BRFSS (253,680 rows, Diabetes_binary)
        ha = client.get("/api/analytics")
        assert ha.status_code == 200
        ha_d = ha.json()
        assert ha_d["schema_mode"] == "dynamic"
        assert ha_d["summary"]["total"] == 253680
        assert ha_d["summary"]["positive"] == 35346
        assert ha_d["summary"]["negative"] == 218334
        assert len(ha_d["correlation_with_outcome"]) == 21

        # 2. Data Drift baseline works on all 21 BRFSS features
        dr = client.get("/api/drift/baseline")
        assert dr.status_code == 200
        dr_d = dr.json()
        assert dr_d["summary"]["total_features"] == 21
        assert len(dr_d["features"]) == 21

        # 3. Prediction schema exposes BRFSS 21 features and predicts with BRFSS models (rejecting Pima-only /predict)
        sc = client.get("/api/predict/schema")
        assert sc.status_code == 200
        sc_d = sc.json()
        assert sc_d["status"] == "ready"
        assert sc_d["is_pima"] is False
        assert len(sc_d["features"]) == 21

        values = {f: sc_d["ranges"][f]["median"] for f in sc_d["features"]}
        pr = client.post(
            "/api/predict/dynamic",
            json={"values": values, "model_name": sc_d["models"][0], "threshold": 0.5},
        )
        assert pr.status_code == 200
        pr_d = pr.json()
        assert 0.0 <= pr_d["probability"] <= 1.0
        assert len(pr_d["all_models"]) == 3

        # Legacy Pima-only /api/predict still safely rejects non-Pima schemas (409)
        r_pima_only = client.post(
            "/api/predict",
            json={"patient": {"Pregnancies": 1, "Age": 30, "DiabetesPedigreeFunction": 0.4}, "model_name": "Random Forest"},
        )
        assert r_pima_only.status_code == 409
    finally:
        client.post("/api/dataset/clear")
