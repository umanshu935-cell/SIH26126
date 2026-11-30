from src.config import MODEL_CHECKPOINT_PATH
from src.models.evaluator import RUGDEvaluator


def main():
    evaluator = RUGDEvaluator(
        model_path=MODEL_CHECKPOINT_PATH,
        architecture="lraspp",
    )
    # Evaluate on 100 samples from the isolated test split
    results = evaluator.evaluate_test_split(
        target_size=(288, 384),
        max_samples=100,
        batch_size=1,
    )
    print("Test split evaluation completed.")


if __name__ == "__main__":
    main()
