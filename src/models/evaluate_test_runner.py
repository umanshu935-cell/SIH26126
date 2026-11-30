from src.config import MODEL_CHECKPOINT_PATH
from src.models.evaluator import RUGDEvaluator


def main():
    evaluator = RUGDEvaluator(
        model_path=MODEL_CHECKPOINT_PATH,
        architecture="lraspp",
    )
    # 1. Apples-to-apples binary traversability on full 733-image validation split
    print("Running apples-to-apples validation evaluation (733 images)...")
    evaluator.evaluate_val_binary_traversability(
        target_size=(288, 384),
        batch_size=1,
    )

    # 2. Full 25-class evaluation on complete 1,924-image isolated test split
    print("Running full isolated test split evaluation (1,924 images)...")
    evaluator.evaluate_test_split(
        target_size=(288, 384),
        max_samples=None,
        batch_size=1,
    )
    print("Validation and full test split evaluations completed.")


if __name__ == "__main__":
    main()
