import os
import numpy as np
import tensorflow as tf
from PIL import Image
from damage_model import build_damage_model

IMG_SIZE        = (224, 224)
BATCH_SIZE      = 16
EPOCHS_FROZEN   = 5
EPOCHS_FINETUNE = 10
MODEL_SAVE_PATH = r"D:\Insurance_fraud_detection\models\damage_model.keras"

CARDD_BASE = r"D:\Insurance_fraud_detection\data\raw\cardd\CarDD_SOD"

def compute_severity(mask_path):
    mask = Image.open(mask_path).convert('L')
    mask_array = np.array(mask, dtype=np.float32)
    severity = np.sum(mask_array > 127) / mask_array.size
    return float(severity)

def load_split(split_name):
    image_dir = os.path.join(CARDD_BASE, split_name,
                             f"{split_name}-Image")
    mask_dir  = os.path.join(CARDD_BASE, split_name,
                             f"{split_name}-Mask")

    image_paths = []
    severities  = []

    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp')
    for filename in sorted(os.listdir(image_dir)):
        if not filename.lower().endswith(valid_ext):
            continue

        img_path  = os.path.join(image_dir, filename)
        mask_name = os.path.splitext(filename)[0] + '.png'
        mask_path = os.path.join(mask_dir, mask_name)

        if not os.path.exists(mask_path):
            continue

        severity = compute_severity(mask_path)
        image_paths.append(img_path)
        severities.append(severity)

    print(f"{split_name}: {len(image_paths)} samples loaded")
    return image_paths, severities


def make_dataset(image_paths, severities):
    paths_ds     = tf.data.Dataset.from_tensor_slices(image_paths)
    severities_ds = tf.data.Dataset.from_tensor_slices(
                        np.array(severities, dtype=np.float32))

    def load_image(path):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3,
                                    expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.cast(img, tf.float32) / 255.0
        return img

    images_ds = paths_ds.map(load_image,
                             num_parallel_calls=tf.data.AUTOTUNE)
    return tf.data.Dataset.zip((images_ds, severities_ds))


def train():
    # Load all 3 splits
    tr_paths,  tr_sev  = load_split("CarDD-TR")
    val_paths, val_sev = load_split("CarDD-VAL")
    te_paths,  te_sev  = load_split("CarDD-TE")

    # Build datasets
    train_ds = make_dataset(tr_paths, tr_sev)\
                .shuffle(500).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    val_ds   = make_dataset(val_paths, val_sev)\
                .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    test_ds  = make_dataset(te_paths, te_sev)\
                .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    # Build model
    model = build_damage_model()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=4,
            restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor='val_loss',
            save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=2, min_lr=1e-7, verbose=1
        )
    ]

    # Phase 1 — frozen base
    print("\nPhase 1: Training top layers only...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FROZEN,
        callbacks=callbacks
    )

    # Phase 2 — fine tune
    print("\nPhase 2: Fine-tuning entire model...")
    for layer in model.layers:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='mse',
        metrics=['mae']
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINETUNE,
        callbacks=callbacks
    )

    # Evaluate on test set
    print("\nEvaluating on test set...")
    results = model.evaluate(test_ds)
    print(f"Test MSE: {results[0]:.4f} | Test MAE: {results[1]:.4f}")

    model.save(MODEL_SAVE_PATH)
    print(f"\nModel saved to {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train()
    print("Training complete!")