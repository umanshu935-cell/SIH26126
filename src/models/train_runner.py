from src.config import MODELS_DIR
from src.models.trainer import RUGDTrainer


def main():
    trainer = RUGDTrainer(
        architecture="lraspp",
        target_size=(288, 384),
        batch_size=8,
        learning_rate=1e-3,
        output_dir=MODELS_DIR,
    )

    # Train for 3 epochs on representative diverse sequence subset
    history = trainer.train(
        epochs=3,
        max_train_samples=400,
        max_val_samples=100,
    )
    print("Training successfully finished.")


if __name__ == "__main__":
    main()
