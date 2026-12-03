
import argparse
import tensorflow as tf

from core.train import train_model


def main():
    parser = argparse.ArgumentParser(
        description="Train and compare improved CNN models."
    )

    parser.add_argument("--data", default="data/train")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)

    args = parser.parse_args()

    model_names = [
        "ResNet50",
        "DenseNet121",
        "EfficientNetB0"
    ]

    for name in model_names:
        print(f"\nStarting improved training: {name}")

        model = train_model(
            name,
            args.data,
            epochs=args.epochs,
            fine_tune_epochs=args.fine_tune_epochs
        )

        del model
        tf.keras.backend.clear_session()

    print("\nAll improved models completed!")


if __name__ == "__main__":
    main()
