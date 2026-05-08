import os
import json
import shutil
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
COCO_BASE   = r"D:\Insurance_fraud_detection\data\raw\cardd\CarDD_COCO"
OUTPUT_BASE = r"D:\Insurance_fraud_detection\data\yolo_dataset"

SPLITS = {
    'train' : 'instances_train2017.json',
    'val'   : 'instances_val2017.json',
    'test'  : 'instances_test2017.json',
}

IMAGE_FOLDERS = {
    'train' : 'train2017',
    'val'   : 'val2017',
    'test'  : 'test2017',
}

CATEGORIES = [
    'dent',
    'scratch',
    'crack',
    'glass shatter',
    'lamp broken',
    'tire flat'
]


# ── Convert Single Split ──────────────────────────────────────────────────────
def convert_split(split_name, json_file, image_folder):
    print(f"\nConverting {split_name} split...")

    # Create output dirs
    img_out   = os.path.join(OUTPUT_BASE, 'images', split_name)
    label_out = os.path.join(OUTPUT_BASE, 'labels', split_name)
    os.makedirs(img_out,   exist_ok=True)
    os.makedirs(label_out, exist_ok=True)

    # Load COCO JSON
    json_path = os.path.join(COCO_BASE, 'annotations', json_file)
    with open(json_path, 'r') as f:
        coco = json.load(f)

    # Build category id → yolo class index map
    # COCO ids start at 1, YOLOv8 starts at 0
    cat_id_to_idx = {}
    for cat in coco['categories']:
        cat_id_to_idx[cat['id']] = cat['id'] - 1

    # Build image id → image info map
    img_id_to_info = {}
    for img in coco['images']:
        img_id_to_info[img['id']] = img

    # Build image id → annotations map
    img_id_to_anns = {}
    for ann in coco['annotations']:
        img_id = ann['image_id']
        if img_id not in img_id_to_anns:
            img_id_to_anns[img_id] = []
        img_id_to_anns[img_id].append(ann)

    # Process each image
    converted = 0
    skipped   = 0

    for img_id, img_info in img_id_to_info.items():
        filename  = img_info['file_name']
        img_w     = img_info['width']
        img_h     = img_info['height']

        # Source image path
        src_img = os.path.join(COCO_BASE, image_folder, filename)
        if not os.path.exists(src_img):
            skipped += 1
            continue

        # Copy image to output
        dst_img = os.path.join(img_out, filename)
        shutil.copy2(src_img, dst_img)

        # Write YOLO label file
        label_filename = os.path.splitext(filename)[0] + '.txt'
        label_path     = os.path.join(label_out, label_filename)

        anns = img_id_to_anns.get(img_id, [])

        with open(label_path, 'w') as lf:
            for ann in anns:
                # Skip invalid annotations
                if ann.get('area', 0) <= 0:
                    continue

                class_idx = cat_id_to_idx[ann['category_id']]

                # COCO bbox: [x_min, y_min, width, height]
                x_min, y_min, w, h = ann['bbox']

                # Convert to YOLO format: [cx, cy, w, h] normalized
                cx = (x_min + w / 2) / img_w
                cy = (y_min + h / 2) / img_h
                nw = w / img_w
                nh = h / img_h

                # Clamp to 0-1
                cx = max(0, min(1, cx))
                cy = max(0, min(1, cy))
                nw = max(0, min(1, nw))
                nh = max(0, min(1, nh))

                lf.write(f"{class_idx} {cx:.6f} {cy:.6f} "
                         f"{nw:.6f} {nh:.6f}\n")

        converted += 1

    print(f"  Converted : {converted} images")
    print(f"  Skipped   : {skipped} images")


# ── Create YAML Config ────────────────────────────────────────────────────────
def create_yaml():
    yaml_path = os.path.join(OUTPUT_BASE, 'cardd.yaml')

    yaml_content = f"""# CarDD YOLOv8 Dataset Config
path  : {OUTPUT_BASE}
train : images/train
val   : images/val
test  : images/test

nc    : {len(CATEGORIES)}
names : {CATEGORIES}
"""
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"\nYAML config saved to: {yaml_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting COCO to YOLOv8 conversion...")

    for split_name, json_file in SPLITS.items():
        convert_split(
            split_name,
            json_file,
            IMAGE_FOLDERS[split_name]
        )

    create_yaml()

    print("\n✅ Conversion complete!")
    print(f"Dataset saved to: {OUTPUT_BASE}")
    print("\nFolder structure created:")
    print("yolo_dataset/")
    print("├── images/")
    print("│   ├── train/")
    print("│   ├── val/")
    print("│   └── test/")
    print("├── labels/")
    print("│   ├── train/")
    print("│   ├── val/")
    print("│   └── test/")
    print("└── cardd.yaml")
