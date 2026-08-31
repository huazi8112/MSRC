from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np


def _require_tensorflow():
    try:
        import tensorflow as tf  # type: ignore
        from tensorflow import keras  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "TensorFlow is required for the EWSNet baseline. Install it with: pip install tensorflow"
        ) from exc
    return tf, keras


def reduce_to_univariate(
    windows: np.ndarray,
    *,
    mode: Literal["mean", "first_channel", "l2_norm"] = "mean",
) -> np.ndarray:
    """Adapt [N, T, D] windows to the univariate format expected by EWSNet."""
    x = np.asarray(windows, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"windows must have shape [N, T, D], got {x.shape}")
    if x.shape[2] == 1:
        return x[:, :, 0]
    if mode == "mean":
        return np.mean(x, axis=2, dtype=np.float32)
    if mode == "first_channel":
        return x[:, :, 0]
    if mode == "l2_norm":
        return np.linalg.norm(x, axis=2).astype(np.float32)
    raise ValueError(f"Unsupported reduce mode '{mode}'.")


def prepare_ewsnet_input(
    windows: np.ndarray,
    *,
    reduce_mode: Literal["mean", "first_channel", "l2_norm"] = "mean",
) -> np.ndarray:
    """Convert [N, T, D] windows into EWSNet input shape [N, 1, T]."""
    uni = reduce_to_univariate(windows, mode=reduce_mode)
    return np.expand_dims(uni.astype(np.float32), axis=1)


def build_binary_ewsnet_model(input_length: int):
    """Build a binary EWSNet-style classifier using the original paper backbone."""
    _, keras = _require_tensorflow()
    regularizers = keras.regularizers
    layers = keras.layers

    ip = layers.Input(shape=(1, int(input_length)))
    x = layers.Permute((2, 1))(ip)
    x = layers.LSTM(128, name="lstm")(x)
    x = layers.Dropout(0.2, name="dropout")(x)

    y = layers.Permute((2, 1))(ip)
    y = layers.Conv1D(128, 8, padding="same", kernel_initializer="he_uniform")(y)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Conv1D(256, 5, padding="same", kernel_initializer="he_uniform")(y)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Conv1D(128, 3, padding="same", kernel_initializer="he_uniform")(y)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.GlobalAveragePooling1D()(y)

    x = layers.Concatenate(name="concatenate")([x, y])
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(0.01), name="dense")(x)
    out = layers.Dense(1, activation="sigmoid", kernel_regularizer=regularizers.l2(0.001), name="binary_output")(x)
    return keras.Model(ip, out, name="ewsnet_binary")


@dataclass(frozen=True)
class EWSNetTrainConfig:
    reduce_mode: Literal["mean", "first_channel", "l2_norm"] = "mean"
    learning_rate: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 20
    patience: int = 5
    freeze_feature_extractor: bool = False
    seed: int = 17


@dataclass(frozen=True)
class EWSNetArtifacts:
    history_rows: tuple[dict[str, float], ...]
    checkpoint_path: Path
    reduce_mode: str


def _set_tf_seed(seed: int) -> None:
    tf, _ = _require_tensorflow()
    tf.keras.utils.set_random_seed(int(seed))


def _freeze_ewsnet_backbone(model) -> None:
    trainable_names = {"dense", "binary_output", "lstm", "dropout", "concatenate"}
    for layer in model.layers:
        layer.trainable = layer.name in trainable_names


def train_binary_ewsnet(
    train_windows: np.ndarray,
    train_labels: np.ndarray,
    val_windows: np.ndarray,
    val_labels: np.ndarray,
    output_dir: str | Path,
    *,
    config: EWSNetTrainConfig = EWSNetTrainConfig(),
):
    """Train an EWSNet-style binary baseline on windowed data."""
    tf, keras = _require_tensorflow()
    _set_tf_seed(config.seed)

    x_train = prepare_ewsnet_input(train_windows, reduce_mode=config.reduce_mode)
    x_val = prepare_ewsnet_input(val_windows, reduce_mode=config.reduce_mode)
    y_train = np.asarray(train_labels, dtype=np.float32).reshape(-1, 1)
    y_val = np.asarray(val_labels, dtype=np.float32).reshape(-1, 1)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path / "best_model.keras"

    model = build_binary_ewsnet_model(input_length=x_train.shape[2])
    if config.freeze_feature_extractor:
        _freeze_ewsnet_backbone(model)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.BinaryAccuracy(name="binary_accuracy"),
            keras.metrics.AUC(name="auroc"),
                keras.metrics.AUC(name="auprc", curve="PR"),
        ],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(config.patience), restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=int(config.max_epochs),
        batch_size=int(config.batch_size),
        callbacks=callbacks,
        verbose=0,
        shuffle=True,
    )

    history_rows: list[dict[str, float]] = []
    history_dict = history.history
    n_epochs = len(history_dict.get("loss", []))
    for epoch_idx in range(n_epochs):
        row: dict[str, float] = {"epoch": float(epoch_idx + 1)}
        for key, values in history_dict.items():
            row[key] = float(values[epoch_idx])
        history_rows.append(row)
    return model, EWSNetArtifacts(
        history_rows=tuple(history_rows),
        checkpoint_path=checkpoint_path,
        reduce_mode=config.reduce_mode,
    )


def predict_binary_ewsnet(model, windows: np.ndarray, *, reduce_mode: Literal["mean", "first_channel", "l2_norm"] = "mean", batch_size: int = 128) -> np.ndarray:
    x = prepare_ewsnet_input(windows, reduce_mode=reduce_mode)
    probs = model.predict(x, batch_size=int(batch_size), verbose=0)
    return np.asarray(probs, dtype=np.float32).reshape(-1)


def plot_ewsnet_probabilities(
    centers: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    *,
    threshold: float,
    event_step: int,
    output_path: str | Path,
    title: str = "EWSNet probabilities",
) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(centers, probs, color="tab:blue", label="prob")
    ax.plot(centers, labels, color="tab:green", alpha=0.7, label="label")
    ax.axhline(float(threshold), color="tab:red", linestyle="--", label="threshold")
    ax.axvline(int(event_step), color="black", linestyle=":")
    ax.set_title(title)
    ax.set_xlabel("window center")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
