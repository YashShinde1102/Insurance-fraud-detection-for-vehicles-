import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_DISABLE_MKL'] = '1'

import tensorflow as tf
from data_loader import get_datasets
from forgery_model import build_forgery_model

EPOCHS_FROZEN   = 10   # increased: was 5, model needs more time on frozen phase
EPOCHS_FINETUNE = 15   # increased: was 10
MODEL_SAVE_PATH = r"D:\Insurance_fraud_detection\models\forgery_model.keras"
RAW_DIR         = r"D:\Insurance_fraud_detection\data\raw"  # ✅ raw images, not ELA

def train():
    print("Loading datasets...")
    train_ds, val_ds = get_datasets(RAW_DIR)

    print("Building model...")
    model = build_forgery_model()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_auc',        # ✅ AUC is better than val_loss for imbalanced data
            patience=5,               # increased: gives model more time to improve
            restore_best_weights=True,
            mode='max',               # ✅ AUC should go UP, not down
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor='val_auc',        # ✅ save best AUC model
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_auc',
            factor=0.5,
            patience=3,               # increased: don't reduce LR too aggressively
            min_lr=1e-7,
            mode='max',               # ✅ AUC should go UP
            verbose=1
        )
    ]

    # Class weights — keeps tampered class from being ignored
    total       = 12614
    n_authentic = 7491
    n_tampered  = 5123
    class_weight = {
        0: total / (2 * n_authentic),  # 0.842
        1: total / (2 * n_tampered)    # 1.230
    }
    print(f"Class weights: {class_weight}")

    # ── Phase 1: Train top layers only ──────────────────────────────────────
    print("\nPhase 1: Training top layers only...")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FROZEN,
        callbacks=callbacks,
        class_weight=class_weight
    )

    # ── Phase 2: Gradual unfreeze — top 50 layers first ─────────────────────
    print("\nPhase 2a: Unfreezing top 50 layers...")
    for layer in model.layers[-50:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    history2a = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=8,
        callbacks=callbacks,
        class_weight=class_weight
    )

    # ── Phase 3: Unfreeze all (except BN) ───────────────────────────────────
    print("\nPhase 2b: Unfreezing entire model...")
    for layer in model.layers:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-6),  # lower LR for full unfreeze
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    history2b = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINETUNE,
        callbacks=callbacks,
        class_weight=class_weight
    )

    model.save(MODEL_SAVE_PATH)
    print(f"\nModel saved to {MODEL_SAVE_PATH}")
    return model, history1, history2a, history2b


if __name__ == "__main__":
    model, history1, history2a, history2b = train()
    print("Training complete!")