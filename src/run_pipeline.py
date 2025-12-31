from src.dataset import train_ds, val_ds
from src.model import build_model, concordance_ccc
from src.callbacks import CCCValidationCallback, SampleMetricCallback
from src.config import EPOCHS
from pathlib import Path
import tensorflow as tf


# Folder lưu checkpoints
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
checkpoint_path = CHECKPOINT_DIR / "best_model_ccc.h5"

# Build và compile model
model = build_model()
model.compile(optimizer='adam', loss='mae', metrics=[concordance_ccc])
model.summary()

# Callbacks
ccc_callbacks = [
    CCCValidationCallback(val_ds),
    SampleMetricCallback(),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        save_best_only=True,
        monitor='val_ccc',
        mode='max',
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        patience=5,
        restore_best_weights=True,
        monitor='val_ccc',
        mode='max',
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        patience=3,
        factor=0.5,
        monitor='val_ccc',
        mode='max',
        verbose=1
    )
]

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=ccc_callbacks
)

print(f"Training xong! Best model lưu tại: {checkpoint_path}")

# Helper load model cho inference
def load_trained_model(weights_path=None):
    model = build_model()
    if weights_path:
        model.load_weights(weights_path)
        print(f"Loaded weights từ {weights_path}")
    return model

if __name__ == "__main__":
    trained_model = load_trained_model(weights_path=str(checkpoint_path))
