import json
import math
import pytest
from fastapi.testclient import TestClient
from roadlab.api import app
from roadlab.core import ROOT, FEATURES, validate_record

client = TestClient(app)


@pytest.fixture
def example():
    return json.loads((ROOT / "artifacts/examples.json").read_text())[0]


def test_health_and_ui():
    assert client.get("/health").json() == {"status": "ready"}
    assert "RoadLab" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_live_prediction(example):
    response = client.post("/api/predict", json={"records": [example]})
    assert response.status_code == 200
    prediction = response.json()["predictions"][0]
    assert prediction["label"] in prediction["scores"]
    assert sum(prediction["scores"].values()) == pytest.approx(1)
    assert all(math.isfinite(p) and 0 <= p <= 1 for p in prediction["scores"].values())


def test_batch_same_as_single(example):
    single = client.post("/api/predict", json={"records": [example]}).json()["predictions"][0]
    batch = client.post("/api/predict", json={"records": [example, example]}).json()["predictions"]
    assert [item["label"] for item in batch] == [single["label"], single["label"]]
    for item in batch:
        assert item["scores"] == pytest.approx(single["scores"])


@pytest.mark.parametrize("change", [{"Hour": -1}, {"Hour": 24}, {"Hour": True}, {"Hour": 3.2}, {"Number_of_vehicles_involved": 0}, {"Weather_conditions": "invented"}, {"Accident_severity": "Fatal injury"}])
def test_invalid_input_rejected(example, change):
    assert client.post("/api/predict", json={"records": [{**example, **change}]}).status_code == 422


def test_missing_feature_rejected(example):
    example.pop("Hour")
    assert client.post("/api/predict", json={"records": [example]}).status_code == 422


def test_explicit_nulls():
    response = client.post("/api/predict", json={"records": [dict.fromkeys(FEATURES)]})
    assert response.status_code == 200


def test_batch_limits(example):
    assert client.post("/api/predict", json={"records": []}).status_code == 422
    assert client.post("/api/predict", json={"records": [example] * 101}).status_code == 422
    assert client.post("/api/predict", json={"records": [example], "extra": 1}).status_code == 422


def test_audit_and_leakage_contract():
    report = json.loads((ROOT / "artifacts/metrics.json").read_text())
    assert report["split"]["profile_overlap"] == 0
    assert report["dataset"]["raw_rows"] == 12316
    assert not set(FEATURES) & {"Accident_severity", "Casualty_severity", "Number_of_casualties", "Cause_of_accident"}
    split = json.loads((ROOT / "artifacts/split_indices.json").read_text())
    assert set(split["train"]).isdisjoint(split["validation"])
    assert set(split["test"]).isdisjoint(split["train"] + split["validation"])


def test_validation_direct(example):
    schema = json.loads((ROOT / "artifacts/schema.json").read_text())
    assert set(validate_record(example, schema)) == set(FEATURES)


def test_missing_artifact_is_service_unavailable(tmp_path, monkeypatch):
    import roadlab.api as api
    api.resources.cache_clear()
    with monkeypatch.context() as context:
        context.setattr(api, "ROOT", tmp_path)
        assert client.get("/health").status_code == 503
        assert client.get("/api/metadata").status_code == 503
    api.resources.cache_clear()


def test_changed_dataset_fails_closed(tmp_path):
    from roadlab.train import run
    data = tmp_path / "changed.csv"
    data.write_text("Accident_severity\nFatal injury\n")
    with pytest.raises(ValueError, match="checksum"):
        run(data, tmp_path / "output")


def test_openapi_documents_batch_limits():
    contract = client.get("/openapi.json").json()
    records = contract["components"]["schemas"]["PredictionRequest"]["properties"]["records"]
    assert records["minItems"] == 1
    assert records["maxItems"] == 100


def test_metadata_reports_both_bootstrap_intervals():
    metrics = client.get("/api/metadata").json()["metrics"]
    profile = metrics["profile_cluster_bootstrap"]

    assert len(metrics["selected_macro_f1_bootstrap_95_ci"]) == 2
    assert profile["interval"] == metrics["selected_macro_f1_profile_cluster_bootstrap_95_ci"]
    assert profile["replicates"] == metrics["bootstrap_replicates"] == 300
    assert profile["test_profile_groups"] == 2258
    audit = metrics["validation_fatal_error_analysis"]
    assert audit["split"] == "validation"
    assert audit["fatal_rows"] == 33
    assert audit["correctly_classified"] + audit["missed"] == audit["fatal_rows"]
    assert sum(item["count"] for item in audit["missed_predictions"]) == audit["missed"]
    assert "not an independent performance estimate" in audit["interpretation"]

def test_development_grouped_cv_metadata_excludes_test_holdout():
    metrics = json.loads((ROOT / "artifacts/metrics.json").read_text())
    cv = metrics["development_grouped_cross_validation"]
    split = metrics["split"]

    assert cv["method"] == "StratifiedGroupKFold"
    assert cv["n_splits"] == 5
    assert cv["development_rows"] == split["rows"]["train"] + split["rows"]["validation"]
    assert "final test holdout is excluded" in cv["scope"].lower()
    assert "no cutoff is selected or recommended" in cv["fatal_score_threshold_method"].lower()
    assert len(cv["folds"]) == 5
    assert all(fold["group_overlap"] == 0 and fold["validation_fatal_rows"] > 0 for fold in cv["folds"])
    development_fatal_rows = (
        split["class_counts"]["train"]["Fatal injury"]
        + split["class_counts"]["validation"]["Fatal injury"]
    )
    assert set(cv["models"]) == {"majority", "balanced_logistic", "balanced_tree", "balanced_forest"}
    for model in cv["models"].values():
        assert model["oof_fatal_rows"] == development_fatal_rows
        assert model["oof_fatal_correct"] <= model["oof_fatal_rows"]
        assert 0 <= model["oof_fatal_recall"] <= 1
        assert 0 <= model["oof_macro_f1"] <= 1
        assert len(model["fold_fatal_recall"]) == 5
        calibration = model["fatal_score_calibration"]
        assert calibration["oof_rows"] == cv["development_rows"]
        assert calibration["fatal_rows"] == development_fatal_rows
        assert 0 <= calibration["brier_score"] <= 1
        assert sum(item["count"] for item in calibration["bins"]) == cv["development_rows"]
        assert "no calibration transform is fitted" in calibration["interpretation"]
        curve = model["fatal_score_threshold_curve"]
        assert len(curve) == 21
        assert [point["threshold"] for point in curve] == pytest.approx([i / 20 for i in range(21)])
        assert all(point["fatal_rows"] == development_fatal_rows for point in curve)
        assert all(0 <= point["fatal_recall"] <= 1 for point in curve)
        assert all(0 <= point["nonfatal_false_alarm_rate"] <= 1 for point in curve)
        assert all(point["fatal_detected"] <= point["fatal_rows"] for point in curve)
        assert all(point["nonfatal_flagged"] <= point["nonfatal_rows"] for point in curve)


def test_fatal_recall_wilson_interval_reflects_small_test_count():
    from roadlab.train import wilson_interval

    lower, upper = wilson_interval(11, 31)
    assert 0 < lower < 11 / 31 < upper < 1
    assert wilson_interval(0, 31)[0] == 0
    assert wilson_interval(31, 31)[1] == 1
    with pytest.raises(ValueError, match="counts"):
        wilson_interval(32, 31)


def test_metrics_include_fatal_recall_interval_for_fixed_test_set():
    metrics = json.loads((ROOT / "artifacts/metrics.json").read_text())
    counts = metrics["selected_fatal_recall_test_counts"]
    interval = metrics["selected_fatal_recall_wilson_95_ci"]
    fatal_rows = metrics["split"]["class_counts"]["test"]["Fatal injury"]
    recall = metrics["models"][metrics["selected"]]["test"]["per_class"]["Fatal injury"]["recall"]

    assert counts == {"detected": 11, "fatal_rows": fatal_rows}
    assert counts["fatal_rows"] == 31
    assert interval[0] < recall < interval[1]
    assert interval == pytest.approx([0.2111665909, 0.5305204594])
    assert 0 <= interval[0] < interval[1] <= 1



def test_fatal_score_calibration_reports_raw_oof_reliability_only():
    from roadlab.train import fatal_score_calibration

    result = fatal_score_calibration(
        ["Fatal injury", "Slight Injury", "Fatal injury", "Serious Injury"],
        [.1, .2, .7, .9],
        n_bins=2,
    )

    assert result["brier_score"] == pytest.approx(.4375)
    assert result["oof_rows"] == 4
    assert result["fatal_rows"] == 2
    assert len(result["bins"]) == 2
    assert result["bins"][0] == {"lower": 0.0, "upper": 0.5, "count": 2, "mean_score": pytest.approx(.15), "fatal_rate": .5}
    assert result["bins"][1] == {"lower": 0.5, "upper": 1.0, "count": 2, "mean_score": pytest.approx(.8), "fatal_rate": .5}
    assert "no calibration transform is fitted" in result["interpretation"]


@pytest.mark.parametrize(("truth", "scores", "n_bins", "match"), [
    (["Fatal injury"], [], 10, "aligned"),
    (["Fatal injury"], [float("nan")], 10, "finite"),
    (["Fatal injury"], [1.1], 10, "finite"),
    (["Fatal injury"], [.5], 1, "at least two"),
    (["Fatal injury"], [.5], True, "integer"),
])
def test_fatal_score_calibration_rejects_invalid_inputs(truth, scores, n_bins, match):
    from roadlab.train import fatal_score_calibration

    with pytest.raises(ValueError, match=match):
        fatal_score_calibration(truth, scores, n_bins=n_bins)

def test_fatal_score_calibration_rejects_absent_or_blank_fatal_label():
    from roadlab.train import fatal_score_calibration

    truth = ["Fatal injury", "Slight Injury"]
    scores = [.5, .5]
    for bad in ("", "   ", None, 3):
        with pytest.raises(ValueError, match="nonempty string"):
            fatal_score_calibration(truth, scores, fatal_label=bad)
    with pytest.raises(ValueError, match="must occur in y"):
        fatal_score_calibration(truth, scores, fatal_label="Fatal")
    with pytest.raises(ValueError, match="must occur in y"):
        fatal_score_calibration(["Slight Injury"], [.5], fatal_label="Fatal injury")


def test_grouped_cv_splits_keep_feature_profiles_together():
    import numpy as np
    from roadlab.train import grouped_cv_splits

    groups = np.repeat(np.arange(30), 2)
    y = np.repeat(np.repeat(["Fatal injury", "Serious Injury", "Slight Injury"], 10), 2)
    validation_counts = np.zeros(len(y), dtype=int)
    classes = set(y)

    folds = grouped_cv_splits(y, groups, n_splits=5)
    assert len(folds) == 5
    for train_rows, validation_rows in folds:
        assert set(groups[train_rows]).isdisjoint(groups[validation_rows])
        assert set(y[train_rows]) == classes
        assert set(y[validation_rows]) == classes
        validation_counts[validation_rows] += 1
    assert np.all(validation_counts == 1)


@pytest.mark.parametrize("n_splits", [2.5, "5", True, None])
def test_grouped_cv_splits_rejects_non_integer_fold_counts(n_splits):
    import numpy as np
    from roadlab.train import grouped_cv_splits

    y = np.repeat(["Fatal injury", "Serious Injury", "Slight Injury"], 10)
    groups = np.tile(np.arange(10), 3)
    with pytest.raises(ValueError, match="integer"):
        grouped_cv_splits(y, groups, n_splits=n_splits)


def test_grouped_cv_splits_rejects_out_of_range_and_bad_inputs():
    import numpy as np
    from roadlab.train import grouped_cv_splits

    y = np.array(["a", "b", "a", "b"])
    groups = np.array([1, 2, 3, 4])
    with pytest.raises(ValueError, match="at least two"):
        grouped_cv_splits(y, groups, n_splits=1)
    with pytest.raises(ValueError, match="at least two"):
        grouped_cv_splits(y, groups, n_splits=5)
    with pytest.raises(ValueError, match="aligned"):
        grouped_cv_splits(y, groups[:3], n_splits=2)
    with pytest.raises(ValueError, match="missing"):
        grouped_cv_splits(y, np.array([1, 2, None, 4], dtype=object), n_splits=2)
    with pytest.raises(ValueError, match="y must not contain missing"):
        grouped_cv_splits(np.array(["a", "b", None, "b"], dtype=object), groups, n_splits=2)
    with pytest.raises(ValueError, match="y must not contain missing"):
        grouped_cv_splits(np.array(["a", "b", np.nan, "b"], dtype=object), groups, n_splits=2)


def test_fatal_score_threshold_curve_exposes_recall_false_alarm_tradeoff():
    from roadlab.train import fatal_score_threshold_curve

    curve = fatal_score_threshold_curve(
        ["Fatal injury", "Fatal injury", "Fatal injury", "Serious Injury", "Slight Injury", "Slight Injury"],
        [.9, .4, .1, .8, .3, .05],
        thresholds=[.5, .2],
    )

    assert curve[0] == {
        "threshold": .5,
        "fatal_detected": 1,
        "fatal_rows": 3,
        "fatal_recall": pytest.approx(1 / 3),
        "nonfatal_flagged": 1,
        "nonfatal_rows": 3,
        "nonfatal_false_alarm_rate": pytest.approx(1 / 3),
        "all_rows_flagged": 2,
    }
    assert curve[1]["fatal_detected"] == 2
    assert curve[1]["fatal_recall"] == pytest.approx(2 / 3)
    assert curve[1]["nonfatal_flagged"] == 2
    assert curve[1]["nonfatal_false_alarm_rate"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(("truth", "scores", "thresholds", "match"), [
    (["Fatal injury"], [], None, "aligned"),
    (["Fatal injury"], [float("nan")], None, "finite"),
    (["Fatal injury"], [1.1], None, "finite"),
    (["Fatal injury"], [.5], [-.1], "thresholds"),
    (["Fatal injury"], [.5], [.5, .5], "thresholds"),
])
def test_fatal_score_threshold_curve_rejects_invalid_inputs(truth, scores, thresholds, match):
    from roadlab.train import fatal_score_threshold_curve

    with pytest.raises(ValueError, match=match):
        fatal_score_threshold_curve(truth, scores, thresholds=thresholds)


@pytest.mark.parametrize("scores", [["0.5"], [True], ["bad"]])
def test_fatal_score_functions_reject_coerced_scores_and_thresholds(scores):
    from roadlab.train import fatal_score_calibration, fatal_score_threshold_curve

    truth = ["Fatal injury"]
    with pytest.raises(ValueError, match="fatal_scores"):
        fatal_score_threshold_curve(truth, scores)
    with pytest.raises(ValueError, match="fatal_scores"):
        fatal_score_calibration(truth, scores)
    with pytest.raises(ValueError, match="thresholds"):
        fatal_score_threshold_curve(truth, [.5], thresholds=scores)


def test_fatal_score_threshold_curve_rejects_absent_or_blank_fatal_label():
    from roadlab.train import fatal_score_threshold_curve

    truth = ["Fatal injury", "Slight Injury"]
    scores = [.5, .5]
    for bad in ("", "   ", None, 3):
        with pytest.raises(ValueError, match="nonempty string"):
            fatal_score_threshold_curve(truth, scores, fatal_label=bad)
    with pytest.raises(ValueError, match="must occur in y"):
        fatal_score_threshold_curve(truth, scores, fatal_label="Fatal")
    with pytest.raises(ValueError, match="must occur in y"):
        fatal_score_threshold_curve(["Slight Injury"], [.5], fatal_label="Fatal injury")


def test_validation_fatal_error_analysis_uses_aggregate_counts():
    from roadlab.train import fatal_error_analysis

    result = fatal_error_analysis(
        ["Fatal injury", "Fatal injury", "Fatal injury", "Serious Injury", "Slight Injury"],
        ["Fatal injury", "Serious Injury", "Slight Injury", "Fatal injury", "Slight Injury"],
        ["Fatal injury", "Serious Injury", "Slight Injury"],
    )

    assert result["split"] == "validation"
    assert result["fatal_rows"] == 3
    assert result["correctly_classified"] == 1
    assert result["missed"] == 2
    assert result["recall"] == pytest.approx(1 / 3)
    assert result["missed_predictions"] == [
        {"label": "Serious Injury", "count": 1},
        {"label": "Slight Injury", "count": 1},
    ]
    assert "not an independent performance estimate" in result["interpretation"]


def test_validation_fatal_error_analysis_handles_no_fatal_rows():
    from roadlab.train import fatal_error_analysis

    result = fatal_error_analysis(["Slight Injury"], ["Slight Injury"], ["Fatal injury", "Slight Injury"])

    assert result["fatal_rows"] == 0
    assert result["recall"] is None
    assert result["missed_predictions"] == []


def test_validation_fatal_error_analysis_rejects_misaligned_rows():
    from roadlab.train import fatal_error_analysis

    with pytest.raises(ValueError, match="aligned"):
        fatal_error_analysis(["Fatal injury"], [], ["Fatal injury", "Slight Injury"])


def test_validation_fatal_error_analysis_missed_counts_reconcile():
    from roadlab.train import fatal_error_analysis

    result = fatal_error_analysis(
        ["Fatal injury", "Fatal injury", "Fatal injury", "Serious Injury"],
        ["Serious Injury", "Slight Injury", "Serious Injury", "Fatal injury"],
        ["Fatal injury", "Serious Injury", "Slight Injury"],
    )

    assert result["missed"] == 3
    assert sum(item["count"] for item in result["missed_predictions"]) == result["missed"]


def test_validation_fatal_error_analysis_rejects_empty_arrays():
    from roadlab.train import fatal_error_analysis

    with pytest.raises(ValueError, match="nonempty"):
        fatal_error_analysis([], [], ["Fatal injury", "Slight Injury"])


@pytest.mark.parametrize("labels", [
    "Fatal injury",
    ["Fatal injury", "Fatal injury"],
    ["Fatal injury", ""],
    ["Fatal injury", 3],
    [],
])
def test_validation_fatal_error_analysis_rejects_bad_labels(labels):
    from roadlab.train import fatal_error_analysis

    with pytest.raises(ValueError):
        fatal_error_analysis(["Fatal injury"], ["Fatal injury"], labels)


def test_validation_fatal_error_analysis_rejects_unknown_fatal_prediction():
    from roadlab.train import fatal_error_analysis

    with pytest.raises(ValueError, match="among labels"):
        fatal_error_analysis(
            ["Fatal injury", "Slight Injury"],
            ["Unknown severity", "Slight Injury"],
            ["Fatal injury", "Slight Injury"],
        )


def test_profile_cluster_bootstrap_is_reproducible():
    import numpy as np
    from roadlab.train import profile_cluster_bootstrap_macro_f1

    truth = np.array(["fatal", "fatal", "serious", "serious", "slight", "slight"])
    predicted = np.array(["fatal", "slight", "serious", "fatal", "slight", "slight"])
    groups = np.array(["profile-a", "profile-a", "profile-b", "profile-b", "profile-c", "profile-c"])
    result = profile_cluster_bootstrap_macro_f1(truth, predicted, groups, ["fatal", "serious", "slight"], n_resamples=100)

    assert result == profile_cluster_bootstrap_macro_f1(
        truth, predicted, groups, ["fatal", "serious", "slight"], n_resamples=100)
    assert result["replicates"] == 100
    assert result["test_profile_groups"] == 3
    assert result["replicates_missing_class"] >= 0
    assert len(result["interval"]) == 2
    assert 0 <= result["interval"][0] <= result["interval"][1] <= 1


def test_profile_cluster_bootstrap_rejects_misaligned_rows():
    import numpy as np
    from roadlab.train import profile_cluster_bootstrap_macro_f1

    with pytest.raises(ValueError, match="aligned"):
        profile_cluster_bootstrap_macro_f1(np.array(["a"]), np.array(["a", "b"]), np.array(["g"]), ["a", "b"])



def test_profile_cluster_bootstrap_macro_f1_rejects_invalid_inputs():
    import numpy as np
    from roadlab.train import profile_cluster_bootstrap_macro_f1

    truth = np.array(["fatal", "serious"])
    predicted = np.array(["fatal", "serious"])
    groups = np.array(["profile-a", "profile-b"])
    labels = ["fatal", "serious"]

    with pytest.raises(ValueError, match="aligned"):
        profile_cluster_bootstrap_macro_f1(truth.reshape(1, 2), predicted, groups, labels)
    with pytest.raises(ValueError, match="unique classes"):
        profile_cluster_bootstrap_macro_f1(truth, predicted, groups, ["fatal", "fatal"])
    with pytest.raises(ValueError, match="unique classes"):
        profile_cluster_bootstrap_macro_f1(truth, predicted, groups, [])
    for bad_labels in (None, 42, [["fatal"], "serious"]):
        with pytest.raises(ValueError, match="unique classes"):
            profile_cluster_bootstrap_macro_f1(truth, predicted, groups, bad_labels)
    for bad_labels in (["fatal", ""], ["fatal", "  "], ["fatal", 7]):
        with pytest.raises(ValueError, match="nonempty strings"):
            profile_cluster_bootstrap_macro_f1(truth, predicted, groups, bad_labels)
    for bad_resamples in (0, 2.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            profile_cluster_bootstrap_macro_f1(
                truth, predicted, groups, labels, n_resamples=bad_resamples)
    for bad_seed in (-1, True, 1.5, "42"):
        with pytest.raises(ValueError, match="seed must be a nonnegative integer"):
            profile_cluster_bootstrap_macro_f1(
                truth, predicted, groups, labels, seed=bad_seed)


def test_profile_cluster_bootstrap_fatal_recall_is_reproducible_and_counted():
    import numpy as np
    from roadlab.train import profile_cluster_bootstrap_fatal_recall

    truth = np.array(["Fatal injury", "Slight Injury", "Fatal injury", "Serious Injury", "Slight Injury"])
    predicted = np.array(["Fatal injury", "Fatal injury", "Serious Injury", "Serious Injury", "Slight Injury"])
    groups = np.array(["repeat", "repeat", "fatal-only", "fatal-only", "single"])
    result = profile_cluster_bootstrap_fatal_recall(truth, predicted, groups, n_resamples=200, seed=7)

    assert result == profile_cluster_bootstrap_fatal_recall(truth, predicted, groups, n_resamples=200, seed=7)
    assert result["fatal_rows"] == 2
    assert result["fatal_correct"] == 1
    assert result["observed_recall"] == .5
    assert result["test_profile_groups"] == 3
    assert result["replicates"] == 200
    assert len(result["interval"]) == 2
    assert 0 <= result["interval"][0] <= result["interval"][1] <= 1
    assert "not incident IDs" in result["interpretation"]


def test_profile_cluster_fatal_recall_bootstrap_rejects_invalid_rows():
    from roadlab.train import profile_cluster_bootstrap_fatal_recall

    with pytest.raises(ValueError, match="aligned"):
        profile_cluster_bootstrap_fatal_recall(["Fatal injury"], [], ["group"])
    with pytest.raises(ValueError, match="missing values"):
        profile_cluster_bootstrap_fatal_recall(["Fatal injury"], ["Fatal injury"], [None])
    with pytest.raises(ValueError, match="occur"):
        profile_cluster_bootstrap_fatal_recall(["Slight Injury"], ["Slight Injury"], ["group"])
    for bad_fatal_label in ("", "   ", None, 3):
        with pytest.raises(ValueError, match="nonempty string"):
            profile_cluster_bootstrap_fatal_recall(
                ["Fatal injury"], ["Fatal injury"], ["group"], fatal_label=bad_fatal_label
            )
    for bad_seed in (-1, True, 1.5, "42"):
        with pytest.raises(ValueError, match="seed must be a nonnegative integer"):
            profile_cluster_bootstrap_fatal_recall(
                ["Fatal injury"], ["Fatal injury"], ["group"], seed=bad_seed
            )


def test_metrics_include_fatal_profile_cluster_bootstrap():
    metrics = json.loads((ROOT / "artifacts/metrics.json").read_text())
    result = metrics["selected_fatal_recall_profile_cluster_bootstrap"]

    assert result["fatal_rows"] == 31
    assert result["fatal_correct"] == 11
    assert result["observed_recall"] == pytest.approx(11 / 31)
    assert result["replicates"] == 1000
    assert result["test_profile_groups"] == 2258
    assert len(result["interval"]) == 2
    assert "not incident IDs" in result["interpretation"]

def test_per_class_recall_intervals_report_counts_and_small_sample_uncertainty():
    from roadlab.train import per_class_recall_intervals

    rows = per_class_recall_intervals(
        ["Fatal injury", "Fatal injury", "Serious Injury", "Slight Injury", "Slight Injury"],
        ["Fatal injury", "Serious Injury", "Serious Injury", "Slight Injury", "Slight Injury"],
        ["Fatal injury", "Serious Injury", "Slight Injury"],
    )

    assert rows[0]["correct"] == 1
    assert rows[0]["total"] == 2
    assert rows[0]["recall"] == pytest.approx(.5)
    assert rows[0]["wilson_95_ci"] == pytest.approx([.094531, .905469], abs=1e-5)
    assert rows[1]["wilson_95_ci"] == pytest.approx([.20655, 1.0], abs=1e-4)
    assert rows[2]["recall"] == 1.0
    assert rows[2]["wilson_95_ci"][1] == 1.0


def test_per_class_recall_intervals_reject_invalid_labels_and_values():
    from roadlab.train import per_class_recall_intervals

    labels = ["Fatal injury", "Serious Injury"]
    with pytest.raises(ValueError, match="labels must be a nonempty sequence"):
        per_class_recall_intervals(["Fatal injury"], ["Fatal injury"], "Fatal injury")
    with pytest.raises(ValueError, match="labels must be a nonempty sequence"):
        per_class_recall_intervals(["Fatal injury"], ["Fatal injury"], [])
    with pytest.raises(ValueError, match="labels must be a nonempty sequence"):
        per_class_recall_intervals(
            ["Fatal injury"], ["Fatal injury"], ["Fatal injury", "Fatal injury"]
        )
    with pytest.raises(ValueError, match="labels must be nonempty strings"):
        per_class_recall_intervals(["Fatal injury"], ["Fatal injury"], ["Fatal injury", ""])
    with pytest.raises(ValueError, match="labels must be nonempty strings"):
        per_class_recall_intervals(["Fatal injury"], ["Fatal injury"], ["Fatal injury", None])
    with pytest.raises(ValueError, match="only contain values listed in labels"):
        per_class_recall_intervals(["Fatal injury", "Slight Injury"], ["Fatal injury", "Fatal injury"], labels)
    with pytest.raises(ValueError, match="only contain values listed in labels"):
        per_class_recall_intervals(["Fatal injury"], ["Slight Injury"], labels)


def test_metadata_includes_intervals_for_each_test_class():
    metrics = client.get("/api/metadata").json()["metrics"]
    rows = metrics["selected_per_class_recall_intervals"]
    assert [row["label"] for row in rows] == metrics["labels"]
    assert all(0 <= row["correct"] <= row["total"] for row in rows)
    assert all(len(row["wilson_95_ci"]) == 2 for row in rows)


def test_validation_fatal_error_analysis_rejects_blank_labels_and_bad_containers():
    from roadlab.train import fatal_error_analysis

    y = ["Fatal injury"]
    prediction = ["Slight Injury"]
    with pytest.raises(ValueError, match="nonempty strings"):
        fatal_error_analysis(y, prediction, ["Fatal injury", "  "])
    with pytest.raises(ValueError, match="sequence of label strings"):
        fatal_error_analysis(y, prediction, None)
    with pytest.raises(ValueError, match="fatal_label must be a nonempty string"):
        fatal_error_analysis(y, prediction, ["Fatal injury", "Slight Injury"], fatal_label=" ")
    with pytest.raises(ValueError, match="fatal_label must be a nonempty string"):
        fatal_error_analysis(y, prediction, ["Fatal injury", "Slight Injury"], fatal_label=7)


def test_evaluate_reports_holdout_scores():
    from roadlab.train import evaluate

    labels = ["Fatal injury", "Slight Injury"]
    result = evaluate(
        ["Fatal injury", "Slight Injury"],
        ["Fatal injury", "Fatal injury"],
        [[0.9, 0.1], [0.6, 0.4]],
        labels,
    )
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["confusion_matrix"] == [[1, 0], [1, 0]]
    assert result["per_class"]["Fatal injury"]["support"] == 1
    integer_result = evaluate(
        ["Fatal injury", "Slight Injury"],
        ["Fatal injury", "Slight Injury"],
        [[1, 0], [0, 1]],
        labels,
    )
    assert integer_result["accuracy"] == pytest.approx(1.0)


@pytest.mark.parametrize(("y", "prediction", "probabilities", "labels", "match"), [
    (["Fatal injury"], [], [[1.0]], ["Fatal injury"], "aligned"),
    ([], [], [], ["Fatal injury"], "aligned"),
    (["Fatal injury"], ["Fatal injury"], [[1.0]], "Fatal injury", "unique classes"),
    (["Fatal injury"], ["Fatal injury"], [[1.0]], [], "unique classes"),
    (["Fatal injury"], ["Fatal injury"], [[1.0]], ["Fatal injury", "Fatal injury"], "unique classes"),
    (["Fatal injury"], ["Fatal injury"], [[1.0, 0.0]], ["Fatal injury", ""], "nonempty strings"),
    (["Fatal injury"], ["Slight Injury"], [[0.5, 0.5]], ["Fatal injury", "Serious Injury"], "only contain values"),
    (["Fatal injury"], ["Fatal injury"], [[1.0]], ["Fatal injury", "Slight Injury"], "one column per label"),
    (["Fatal injury"], ["Fatal injury"], [[float("nan"), 0.1]], ["Fatal injury", "Slight Injury"], "finite"),
    (["Fatal injury"], ["Fatal injury"], [[1.2, -0.2]], ["Fatal injury", "Slight Injury"], "between zero and one"),
    (["Fatal injury"], ["Fatal injury"], [[0.5, 0.4]], ["Fatal injury", "Slight Injury"], "sum to one"),
    (["Fatal injury"], ["Fatal injury"], [["a", "b"]], ["Fatal injury", "Slight Injury"], "numeric"),
    (["Fatal injury"], ["Fatal injury"], [[True, False]], ["Fatal injury", "Slight Injury"], "numeric"),
    (["Fatal injury"], ["Fatal injury"], [["0.9", "0.1"]], ["Fatal injury", "Slight Injury"], "numeric"),
    (["Fatal injury"], ["Fatal injury"], [[0.9, "0.1"]], ["Fatal injury", "Slight Injury"], "numeric"),
])
def test_evaluate_rejects_invalid_inputs(y, prediction, probabilities, labels, match):
    from roadlab.train import evaluate

    with pytest.raises(ValueError, match=match):
        evaluate(y, prediction, probabilities, labels)


def test_validation_rejects_bad_record_and_schema_shapes(example):
    schema = json.loads((ROOT / "artifacts/schema.json").read_text())
    for bad_record in (None, [], "record", 42):
        with pytest.raises(ValueError, match="record must be an object"):
            validate_record(bad_record, schema)
    for bad_schema in (None, {}, {"categories": {}}, {"categories": {"Day_of_week": ["Monday"]}}, []):
        with pytest.raises(ValueError, match="schema must define supported categories"):
            validate_record(example, bad_schema)
    assert set(validate_record(example, schema)) == set(FEATURES)


def test_features_from_raw_derives_hour_and_rejects_bad_inputs():
    import pandas as pd

    from roadlab.core import CATEGORICAL, FEATURES, features_from_raw

    good = pd.DataFrame({
        "Time": ["1:06:00", "17:02:00"],
        "Number_of_vehicles_involved": [2, 1],
        **{column: ["x", "y"] for column in CATEGORICAL},
    })
    result = features_from_raw(good)
    assert list(result.columns) == FEATURES
    assert result["Hour"].tolist() == [1, 17]
    assert result["Number_of_vehicles_involved"].tolist() == [2, 1]
    with pytest.raises(ValueError, match="DataFrame"):
        features_from_raw([{"Time": "01:00:00"}])
    with pytest.raises(ValueError, match="missing required columns"):
        features_from_raw(good.drop(columns=["Time"]))
    with pytest.raises(ValueError, match="missing required columns"):
        features_from_raw(good.drop(columns=[CATEGORICAL[0]]))
    bad_time = good.copy()
    bad_time.loc[0, "Time"] = "not-a-time"
    with pytest.raises(ValueError, match="HH:MM:SS"):
        features_from_raw(bad_time)
    missing_time = good.copy()
    missing_time.loc[1, "Time"] = None
    with pytest.raises(ValueError, match="HH:MM:SS"):
        features_from_raw(missing_time)
    for bad_vehicles_value in ("two", None, 0, -1, 1.5, float("nan"), True, False):
        bad_vehicles = good.copy()
        bad_vehicles["Number_of_vehicles_involved"] = [bad_vehicles_value, 1]
        with pytest.raises(ValueError, match="positive whole numbers"):
            features_from_raw(bad_vehicles)
    with pytest.raises(ValueError, match="at least one row"):
        features_from_raw(good.iloc[0:0])
    duplicated_time = pd.concat([good, good[["Time"]]], axis=1)
    with pytest.raises(ValueError, match="duplicate columns"):
        features_from_raw(duplicated_time)
