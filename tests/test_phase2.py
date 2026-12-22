import numpy as np
import pandas as pd
import pytest

from svleval import DatasetError, Evaluator, PreprocessingError


def mixed_data():
    return pd.DataFrame({
        "age": [20, 25, np.nan, 40, 35, 28, 31, 45, 50, 22, 27, 33],
        "income": [30.0, 45.0, 50.0, np.nan, 70.0, 42.0, 55.0, 80.0, 90.0, 35.0, 48.0, 60.0],
        "city": ["A", "B", "A", "C", None, "B", "A", "C", "B", "A", "C", "B"],
        "member": [True, False, True, True, False, True, False, True, False, True, False, True],
        "target": [0, 1] * 6,
    })


def test_mixed_numeric_and_categorical_preprocessing():
    result = Evaluator("target", random_state=7).fit_preprocessor(mixed_data())
    assert result.X_train.shape[0] == len(result.y_train)
    assert result.X_test.shape[0] == len(result.y_test)
    assert result.numeric_columns == ["age", "income"]
    assert result.categorical_columns == ["city", "member"]
    assert len(result.feature_names) == result.X_train.shape[1]


def test_missing_values_are_imputed():
    result = Evaluator("target", random_state=7).fit_preprocessor(mixed_data())
    train = result.X_train.toarray() if hasattr(result.X_train, "toarray") else result.X_train
    test = result.X_test.toarray() if hasattr(result.X_test, "toarray") else result.X_test
    assert np.isfinite(train.astype(float)).all()
    assert np.isfinite(test.astype(float)).all()


def test_preprocessor_is_fitted_only_on_training_data():
    frame = mixed_data()
    evaluator = Evaluator("target", test_size=0.25, random_state=3)
    split = evaluator.prepare_data(frame)
    result = evaluator.fit_preprocessor()
    train_median = split.X_train["age"].median()
    fitted_median = result.preprocessor.named_transformers_["numeric"].named_steps["imputer"].statistics_[0]
    assert fitted_median == train_median


def test_unseen_test_category_is_handled():
    frame = pd.DataFrame({
        "category": ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b"],
        "target": [0, 1] * 5,
    })
    evaluator = Evaluator("target", test_size=0.2, random_state=1, stratify=False)
    split = evaluator.prepare_data(frame)
    split.X_test.iloc[0, 0] = "unseen-category"
    from svleval.preprocessing import preprocess_split
    result = preprocess_split(split)
    assert result.X_test.shape[1] == result.X_train.shape[1]


def test_all_missing_numeric_column_is_retained():
    frame = pd.DataFrame({"empty_numeric": [np.nan] * 10, "target": [0, 1] * 5})
    result = Evaluator("target", random_state=1).fit_preprocessor(frame)
    assert result.X_train.shape[1] == 1
    assert np.isfinite(result.X_train).all()


def test_original_dataframe_is_not_modified():
    frame = mixed_data()
    before = frame.copy(deep=True)
    Evaluator("target", random_state=7).fit_preprocessor(frame)
    pd.testing.assert_frame_equal(frame, before)


def test_datetime_feature_raises_clear_error():
    frame = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=10),
        "target": [0, 1] * 5,
    })
    with pytest.raises(PreprocessingError, match="Unsupported feature data type"):
        Evaluator("target", random_state=1).fit_preprocessor(frame)


def test_fit_preprocessor_requires_data_or_previous_split():
    evaluator = Evaluator("target")
    with pytest.raises(DatasetError, match="No dataset has been prepared"):
        evaluator.fit_preprocessor()
