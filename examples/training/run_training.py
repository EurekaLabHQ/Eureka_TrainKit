"""Small CPU-only traditional and PyTorch training demonstration.

Install the ``classic`` extra for the first path and ``dl`` for the second.
"""

import numpy as np

from trainkit.training import TrainingEngine


def main() -> None:
    features = np.linspace(-2, 2, 40, dtype=np.float32).reshape(-1, 1)
    labels = (features[:, 0] > 0).astype(np.int64)

    classical = TrainingEngine(
        model_type="logistic_regression",
        random_state=42,
    ).train(features, labels, validation_data=(features, labels))
    print("Logistic regression:", classical.history[-1])

    try:
        import torch  # noqa: F401
    except ImportError:
        print("PyTorch is not installed; install '[dl]' for the MLP demonstration.")
        return

    deep = TrainingEngine(
        model_type="mlp",
        framework="pytorch",
        epochs=5,
        batch_size=8,
        learning_rate=0.05,
        device="cpu",
        model_params={"hidden_dims": [8]},
        random_state=42,
    ).train(features, labels, validation_data=(features, labels))
    print("PyTorch MLP epochs/steps:", deep.epochs, deep.steps)
    print("PyTorch MLP final metrics:", deep.history[-1])


if __name__ == "__main__":
    main()
