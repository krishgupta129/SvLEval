import pandas as pd
import pytest

from svleval import DatasetError, Evaluator, SplitError, TargetError


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "age": list(range(20, 40)),
        "city": ["A", "B"] * 10,
        "outcome": [0, 1] * 10,
    })


def test_dataframe_input_and_split(sample_data):
    result = Evaluator(target="outcome", random_state=7).prepare_data(sample_data)
    assert len(result.X_train) == 16
    assert len(result.X_test) == 4
    assert result.stratified is True
    assert "outcome" not in result.X_train.columns


def test_reproducible_split(sample_data):
    first = Evaluator(target="outcome", random_state=19).prepare_data(sample_data)
    second = Evaluator(target="outcome", random_state=19).prepare_data(sample_data)
    pd.testing.assert_frame_equal(first.X_train, second.X_train)
    pd.testing.assert_series_equal(first.y_test, second.y_test)


def test_input_dataframe_is_not_modified(sample_data):
    original = sample_data.copy(deep=True)
    Evaluator(target="outcome").prepare_data(sample_data)
    pd.testing.assert_frame_equal(sample_data, original)


def test_missing_target_column(sample_data):
    with pytest.raises(TargetError, match="was not found"):
        Evaluator(target="missing").prepare_data(sample_data)


def test_missing_target_values_are_rejected(sample_data):
    sample_data.loc[0, "outcome"] = None
    with pytest.raises(TargetError, match="missing value"):
        Evaluator(target="outcome").prepare_data(sample_data)


def test_single_class_target_is_rejected(sample_data):
    sample_data["outcome"] = 1
    with pytest.raises(TargetError, match="at least two"):
        Evaluator(target="outcome").prepare_data(sample_data)


def test_empty_dataframe_is_rejected():
    with pytest.raises(DatasetError, match="empty"):
        Evaluator(target="target").prepare_data(pd.DataFrame())


def test_invalid_test_size_is_rejected(sample_data):
    with pytest.raises(SplitError, match="test_size"):
        Evaluator(target="outcome", test_size=1.0).prepare_data(sample_data)


def test_rare_classes_disable_stratification():
    data = pd.DataFrame({"feature": range(8), "target": [0, 0, 0, 0, 0, 0, 0, 1]})
    result = Evaluator(target="target", test_size=0.25).prepare_data(data)
    assert result.stratified is False


def test_unsupported_input_is_rejected():
    with pytest.raises(DatasetError, match="Unsupported data input"):
        Evaluator(target="target").prepare_data([1, 2, 3])


def test_csv_path_input(tmp_path, sample_data):
    csv_path = tmp_path / "sample.csv"
    sample_data.to_csv(csv_path, index=False)
    result = Evaluator(target="outcome").prepare_data(csv_path)
    assert len(result.X_train) + len(result.X_test) == len(sample_data)


def test_nonexistent_csv_path_is_rejected(tmp_path):
    with pytest.raises(DatasetError, match="does not exist"):
        Evaluator(target="target").prepare_data(tmp_path / "missing.csv")
