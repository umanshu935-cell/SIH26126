"""Evaluates trained segmentation model on the test split."""

from src.models.evaluator import RUGDEvaluator


def main():
    evaluator = RUGDEvaluator(
        model_path=r"C:\SIH26126\outputs\models\best_model.pt",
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
