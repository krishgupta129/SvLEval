
import pandas as pd
import traceback
from pathlib import Path
from svleval import Evaluator

DATA_DIR = Path(__file__).resolve().parent.parent / "test_datasets"

DATASETS = {
    "01_severe_imbalance_binary.csv": "renewed",
    "02_imbalanced_multiclass.csv": "membership_tier",
    "03_high_cardinality_categories.csv": "fraud",
    "04_small_dataset.csv": "sample_type",
    "05_noisy_overlapping_multiclass.csv": "risk_band",
}

for filename, target in DATASETS.items():

    print("\n" + "=" * 65)
    print(f"TESTING: {filename}")
    print("=" * 65)

    try:
        df = pd.read_csv(DATA_DIR / filename)

        print("Dataset shape:", df.shape)
        print("Target:", target)
        print("Class distribution:")
        print(df[target].value_counts())

        evaluator = Evaluator(
            target=target,
            test_size=0.2,
            random_state=42
        )

        results = evaluator.fit_evaluate(df)

        print("\nLEADERBOARD")
        print(results.leaderboard)

        print("\nBEST MODEL")
        print(results.best_model_name)

        print("\nMETRICS")
        print(results.metrics)

        print("\nFAILURES")
        print(results.failures)

        print("\nSTATUS: COMPLETED")

    except Exception:
        print("\nSTATUS: FAILED")
        traceback.print_exc()

print("\nALL DATASET TESTS FINISHED")
