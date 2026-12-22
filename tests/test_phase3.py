import numpy as np
import pandas as pd

from svleval import Evaluator, MODEL_NAMES


def classification_data(n=120):
    rng = np.random.RandomState(17)
    age = rng.normal(35, 10, n)
    income = rng.normal(60000, 15000, n)
    city = np.where(np.arange(n) % 3 == 0, "Delhi", np.where(np.arange(n) % 3 == 1, "Pune", "Jaipur"))
    target = ((age > 35).astype(int) ^ (income > 60000).astype(int))
    return pd.DataFrame({"age": age, "income": income, "city": city, "target": target})


def test_registry_contains_all_15_models():
    assert len(MODEL_NAMES) == 15
    assert len(set(MODEL_NAMES)) == 15


def test_all_models_are_trained_and_reported():
    results = Evaluator("target", random_state=11).fit_evaluate(classification_data())
    assert len(results.model_runs) == 15
    assert results.trained_count == 15
    assert results.failed_count == 0
    assert set(results.models) == set(MODEL_NAMES)
    assert set(results.summary["status"]) == {"trained"}


def test_every_model_has_an_independent_preprocessor():
    results = Evaluator("target", random_state=11).fit_evaluate(classification_data())
    preprocessors = [pipeline.named_steps["preprocessor"] for pipeline in results.models.values()]
    assert len({id(item) for item in preprocessors}) == 15


def test_every_model_uses_same_train_test_rows():
    frame = classification_data()
    results = Evaluator("target", random_state=11).fit_evaluate(frame)
    expected_train = results.split.X_train.index
    expected_test = results.split.X_test.index
    for pipeline in results.models.values():
        preprocessor = pipeline.named_steps["preprocessor"]
        assert list(preprocessor.feature_names_in_) == list(results.split.X_train.columns)
    assert len(expected_train) + len(expected_test) == len(frame)


def test_models_can_predict_unseen_test_rows():
    results = Evaluator("target", random_state=11).fit_evaluate(classification_data())
    for pipeline in results.models.values():
        predictions = pipeline.predict(results.split.X_test)
        assert len(predictions) == len(results.split.y_test)


def test_original_dataframe_is_not_modified_by_training():
    frame = classification_data()
    before = frame.copy(deep=True)
    Evaluator("target", random_state=11).fit_evaluate(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_random_state_reproduces_split_and_model_predictions():
    frame = classification_data()
    first = Evaluator("target", random_state=23).fit_evaluate(frame)
    second = Evaluator("target", random_state=23).fit_evaluate(frame)
    pd.testing.assert_frame_equal(first.split.X_train, second.split.X_train)
    for name in MODEL_NAMES:
        np.testing.assert_array_equal(
            first.models[name].predict(first.split.X_test),
            second.models[name].predict(second.split.X_test),
        )


def test_phase4_metrics_and_leaderboard_are_available():
    results = Evaluator("target", random_state=11).fit_evaluate(classification_data())
    assert len(results.metrics) == 15
    assert len(results.leaderboard) == 15
    assert results.leaderboard["rank"].tolist() == list(range(1, 16))
    assert results.leaderboard["f1_macro"].notna().all()
    assert results.leaderboard.iloc[0]["f1_macro"] >= results.leaderboard.iloc[-1]["f1_macro"]


def test_phase4_diagnostics_include_confusion_matrix_and_report():
    results = Evaluator("target", random_state=11).fit_evaluate(classification_data())
    diagnostic = results.diagnostics["Random Forest"]
    assert len(diagnostic["confusion_matrix"]) == 2
    assert "macro avg" in diagnostic["classification_report"]
    assert len(diagnostic["y_pred"]) == len(results.split.y_test)


def test_phase4_metrics_are_bounded_where_applicable():
    results = Evaluator("target", random_state=11).fit_evaluate(classification_data())
    for metric in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc", "pr_auc"):
        values = results.metrics[metric].dropna()
        assert ((values >= 0) & (values <= 1)).all()


def test_phase4_multiclass_evaluation():
    rng = np.random.RandomState(31)
    frame = pd.DataFrame({
        "x1": rng.normal(size=180),
        "x2": rng.normal(size=180),
        "category": np.tile(["a", "b", "c"], 60),
    })
    frame["target"] = np.where(frame["x1"] > 0.6, "high", np.where(frame["x1"] < -0.6, "low", "mid"))
    results = Evaluator("target", random_state=5).fit_evaluate(frame)
    assert len(results.leaderboard) > 0
    assert len(results.diagnostics["Decision Tree"]["labels"]) == 3


def test_phase4_best_model_matches_leaderboard():
    results = Evaluator("target", random_state=11).fit_evaluate(classification_data())
    assert results.best_model_name == results.leaderboard.iloc[0]["model"]
    assert results.best_model is results.models[results.best_model_name]
