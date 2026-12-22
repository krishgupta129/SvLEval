# SvLEval Phase 4 Test Datasets

These are synthetic datasets created specifically for exercising SvLEval's classification and evaluation workflow.
They are not real customer, financial, medical, or personal records.

## Files

1. `01_severe_imbalance_binary.csv`
   - 5,000 rows; binary target `renewed`.
   - Strong class imbalance, mixed numeric/categorical features, and missing feature values.
   - Useful for checking macro vs weighted metrics, PR-AUC, and class-sensitive diagnostics.

2. `02_imbalanced_multiclass.csv`
   - 3,200 rows; four-class target `membership_tier`.
   - Uneven class frequencies, overlapping numerical distributions, categorical features, and missing values.
   - Useful for multiclass metric handling and per-class reports.

3. `03_high_cardinality_categories.csv`
   - 2,800 rows; binary target `fraud`.
   - Includes 180 possible `merchant_id` categories, rare categories, mixed features, and missing values.
   - Useful for testing one-hot encoding and unseen/rare categories. Note: this is synthetic and not a fraud benchmark.

4. `04_small_dataset.csv`
   - 72 rows; binary target `sample_type`.
   - Small sample size with a few missing feature values.
   - Useful for checking split constraints, instability, and model failures on small data.

5. `05_noisy_overlapping_multiclass.csv`
   - 1,800 rows; three-class target `risk_band`.
   - Deliberately overlapping class distributions, noisy features, and missing values.
   - Useful for checking that the leaderboard does not imply perfect separation.

## Suggested run order

Start with `04_small_dataset.csv` to catch small-sample issues, then `02_imbalanced_multiclass.csv`,
`01_severe_imbalance_binary.csv`, `03_high_cardinality_categories.csv`, and finally
`05_noisy_overlapping_multiclass.csv`.

## Usage

For each CSV, set `target` to the target column listed above. Use the same `test_size` and `random_state`
when comparing runs. Record:
- whether all models completed or which failed;
- leaderboard output;
- whether metrics are finite and in valid ranges;
- confusion matrix dimensions;
- any warnings or exceptions.

Do not expect a fixed leaderboard order across library versions or environments.
