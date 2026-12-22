# SvLEval

**SvLEval (Supervised Learning Evaluator)** is a Python package in development for comparing supervised classification algorithms through a consistent, reproducible evaluation pipeline.

## Development status

- **Phase 1 complete:** CSV/DataFrame loading, dataset validation, target separation, and reproducible train-test splitting.
- **Phase 2 complete in this development build:** automatic numeric/categorical detection, imputation, scaling, one-hot encoding, and leakage-safe preprocessing.
- **Phase 3 complete in this development build:** all 15 built-in classifiers, independent leakage-safe preprocessing pipelines, per-model failure isolation, and training status summaries.
- **Phase 4 planned:** classification metrics, per-model diagnostics, and comparative leaderboard.

## Installation for local development

```bash
python -m pip install -e ".[dev]"
```

## Prepare and preprocess a dataset

```python
import pandas as pd
from svleval import Evaluator

data = pd.read_csv("dataset.csv")
evaluator = Evaluator(target="Outcome", test_size=0.2, random_state=42)

split = evaluator.prepare_data(data)
print("Stratified:", split.stratified)

processed = evaluator.fit_preprocessor()
print("Training shape:", processed.X_train.shape)
print("Test shape:", processed.X_test.shape)
print("Processed features:", processed.feature_names)
```

You can also pass a DataFrame or CSV path directly to `fit_preprocessor(data)`.

## Phase 2 preprocessing behavior

- Numeric columns: median imputation followed by `StandardScaler`.
- Categorical and boolean columns: explicit missing-value category followed by `OneHotEncoder(handle_unknown="ignore")`.
- Datetime and other unsupported feature types: clear `PreprocessingError`; convert them explicitly before evaluation.
- Transformers are fitted only on the training partition. The test partition is transformed using those fitted training-only transformers.
- The original input DataFrame is not modified.
- An all-missing numeric training column is retained and imputed safely.

## Phase 3: train all built-in classifiers

```python
import pandas as pd
from svleval import Evaluator

data = pd.read_csv("dataset.csv")
evaluator = Evaluator(target="Outcome", test_size=0.2, random_state=42)
results = evaluator.fit_evaluate(data)

print(results.summary)
print("Trained:", results.trained_count)
print("Failed:", results.failed_count)
print("Training failures:", results.failures)

# A fitted scikit-learn Pipeline for each successful model
for model_name, pipeline in results.models.items():
    predictions = pipeline.predict(results.split.X_test)
    print(model_name, predictions[:5])
```

SvLEval v1.0.0 trains all 15 built-in classifiers automatically. Selecting model names is intentionally deferred to a future release. Each classifier gets an independent clone of the preprocessing pipeline, fitted only on the shared training partition. If one classifier fails, its error is recorded and the remaining classifiers continue. `results.summary` reports training status and warning counts. Phase 4 will add evaluation metrics and model ranking.

## Run tests

```bash
python -m pytest -v
```

## License

MIT


## Phase 4: Evaluation and diagnostics

`fit_evaluate()` now returns test-set metrics for every successfully trained classifier, a ranked `results.leaderboard`, a per-model `results.diagnostics` mapping (confusion matrix and classification report), and a `results.metrics` DataFrame. The leaderboard is ordered by macro F1, then accuracy. ROC-AUC, PR-AUC (average precision), and log loss are reported when the estimator exposes compatible scores; otherwise the corresponding value is `None`. The `best_model_name` and `best_model` properties expose the top-ranked model.

```python
results = evaluator.fit_evaluate(df)
print(results.leaderboard)
print(results.best_model_name)
print(results.metrics)
print(results.diagnostics["Random Forest"]["confusion_matrix"])
```
