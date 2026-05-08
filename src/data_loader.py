import os
import random
import tensorflow as tf

IMG_SIZE   = (224, 224)
BATCH_SIZE = 16

def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.random_brightness(img, 0.1)
    img = tf.image.random_contrast(img, 0.9, 1.1)
    img = tf.clip_by_value(img, 0.0, 1.0)
    return img, label

def load_any_image(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

def get_datasets(raw_dir):
    authentic_dir = os.path.join(raw_dir, 'casia', 'CASIA2', 'Au')
    tampered_dir  = os.path.join(raw_dir, 'casia', 'CASIA2', 'Tp')

    valid_ext = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')

    authentic_paths = [os.path.join(authentic_dir, f)
                       for f in os.listdir(authentic_dir)
                       if f.lower().endswith(valid_ext)
                       and not f.startswith('.')]

    tampered_paths  = [os.path.join(tampered_dir, f)
                       for f in os.listdir(tampered_dir)
                       if f.lower().endswith(valid_ext)
                       and f!='Thumbs.db'
                       and not f.startswith('.')]

    all_paths  = authentic_paths + tampered_paths
    all_labels = [0] * len(authentic_paths) + [1] * len(tampered_paths)

    print(f"Authentic: {len(authentic_paths)} | Tampered: {len(tampered_paths)}")
    print(f"Total    : {len(all_paths)}")

    # Shuffle BEFORE split
    combined = list(zip(all_paths, all_labels))
    random.seed(42)
    random.shuffle(combined)
    all_paths, all_labels = zip(*combined)

    # 80/20 split
    split        = int(0.8 * len(all_paths))
    train_paths  = list(all_paths[:split])
    train_labels = list(all_labels[:split])
    val_paths    = list(all_paths[split:])
    val_labels   = list(all_labels[split:])

    print(f"Train : {len(train_paths)} | Val: {len(val_paths)}")
    print(f"Train → authentic: {train_labels.count(0)} | tampered: {train_labels.count(1)}")
    print(f"Val   → authentic: {val_labels.count(0)}   | tampered: {val_labels.count(1)}")

    # Abort early if paths are wrong
    assert len(authentic_paths) > 0, f"No images found in: {authentic_dir}"
    assert len(tampered_paths)  > 0, f"No images found in: {tampered_dir}"
    assert val_labels.count(0)  > 0, "Val has no authentic samples"
    assert val_labels.count(1)  > 0, "Val has no tampered samples"

    train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    train_ds = train_ds.map(load_any_image, num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.map(augment,        num_parallel_calls=tf.data.AUTOTUNE)
    train_ds = train_ds.shuffle(500).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
    val_ds = val_ds.map(load_any_image, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds


if __name__ == "__main__":
    train_ds, val_ds = get_datasets(
        r"D:\Insurance_fraud_detection\data\raw"  # ✅ stop here, function handles the rest
    )
    print("Data loader working correctly!")