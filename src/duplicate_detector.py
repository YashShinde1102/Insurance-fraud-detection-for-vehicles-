import os
import numpy as np
import imagehash
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB4

IMG_SIZE = (224, 224)

# ── Part 1: Perceptual Hashing ────────────────────────────────────────────────

def compute_phash(image_path):
    img = Image.open(image_path).convert('RGB')
    return imagehash.phash(img)


def build_hash_database(image_folder):
    database = {}
    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp')

    for filename in os.listdir(image_folder):
        if not filename.lower().endswith(valid_ext):
            continue
        path = os.path.join(image_folder, filename)
        try:
            database[filename] = compute_phash(path)
        except Exception as e:
            print(f"Skipping {filename}: {e}")

    print(f"Hash database built: {len(database)} images")
    return database


def find_duplicates_phash(new_image_path, database, threshold=10):
    new_hash = compute_phash(new_image_path)
    matches  = []

    for claim_id, stored_hash in database.items():
        distance = new_hash - stored_hash
        if distance <= threshold:
            matches.append({
                'claim_id' : claim_id,
                'distance' : distance,
                'similarity': round((1 - distance / 64) * 100, 2)
            })

    matches.sort(key=lambda x: x['distance'])
    return matches


# ── Part 2: Siamese Network ───────────────────────────────────────────────────

def build_encoder():
    base = EfficientNetB4(
        include_top=False,
        weights='imagenet',
        input_shape=(224, 224, 3)
    )
    base.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dense(128)(x)

    return Model(inputs=base.input, outputs=x, name='encoder')


def build_siamese_network():
    encoder = build_encoder()

    input_a = layers.Input(shape=(224, 224, 3), name='image_a')
    input_b = layers.Input(shape=(224, 224, 3), name='image_b')

    embed_a = encoder(input_a)
    embed_b = encoder(input_b)

    # L1 distance between embeddings
    distance = layers.Lambda(
        lambda tensors: tf.abs(tensors[0] - tensors[1])
    )([embed_a, embed_b])

    output = layers.Dense(1, activation='sigmoid')(distance)

    model = Model(inputs=[input_a, input_b], outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model


def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_duplicate_siamese(model, image_path_a, image_path_b):
    img_a = preprocess_image(image_path_a)
    img_b = preprocess_image(image_path_b)
    score = model.predict([img_a, img_b], verbose=0)[0][0]
    return float(score)


# ── Part 3: Combined Check ────────────────────────────────────────────────────

def check_duplicate(new_image_path, database,
                    siamese_model=None, threshold=10):

    result = {
        'is_duplicate'     : False,
        'phash_matches'    : [],
        'siamese_score'    : None,
        'duplicate_flag'   : 0
    }

    # Step 1 — fast pHash check
    matches = find_duplicates_phash(new_image_path, database, threshold)
    result['phash_matches'] = matches

    if len(matches) == 0:
        return result

    # Step 2 — confirm with Siamese if available
    if siamese_model is not None:
        best_match_path = matches[0]['claim_id']
        score = predict_duplicate_siamese(
            siamese_model, new_image_path, best_match_path
        )
        result['siamese_score'] = score
        result['is_duplicate']  = score > 0.5
        result['duplicate_flag'] = 1 if score > 0.5 else 0
    else:
        result['is_duplicate']  = True
        result['duplicate_flag'] = 1

    return result


if __name__ == "__main__":
    siamese = build_siamese_network()
    siamese.summary()
    print("Duplicate detector ready!")