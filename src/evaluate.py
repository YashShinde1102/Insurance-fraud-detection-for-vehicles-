import os
from PIL import Image, ImageChops, ImageEnhance
import cv2
import io
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL']  = '3'
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import joblib
import torch
import torchvision.models as models
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from sklearn.metrics import (roc_curve, auc,
                             confusion_matrix,
                             classification_report,
                             ConfusionMatrixDisplay)
from data_loader import get_datasets
from fraud_scorer import generate_synthetic_data
from train_damage import load_split, make_dataset

RESULTS_DIR   = r"D:\Insurance_fraud_detection\results\plots"
DAMAGE_MODEL  = r"D:\Insurance_fraud_detection\models\damage_model.keras"
FORGERY_MODEL = r"D:\Insurance_fraud_detection\models\forgery_model.pth"
SCORER_MODEL  = r"D:\Insurance_fraud_detection\models\fraud_scorer.pkl"
ELA_DIR       = r"D:\Insurance_fraud_detection\data\processed\ela_maps"
CASIA_AU      = r"D:\Insurance_fraud_detection\data\processed\ela_maps\authentic"
CASIA_TP      = r"D:\Insurance_fraud_detection\data\processed\ela_maps\tampered"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ── 1. Forgery Model Evaluation (PyTorch) ─────────────────────────────────────

def load_forgery_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=7,
                            stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(
        FORGERY_MODEL, map_location=device
    ))
    model = model.to(device)
    model.eval()
    return model, device


def evaluate_forgery_model():
    print("\n── Evaluating Forgery Detection Model (PyTorch) ──")
    print("Loading model...")
    model, device = load_forgery_model()
    print("Model loaded!")

    # Exact same ELA as Colab
    def convert_to_ela(path, quality=90):
        image      = Image.open(path).convert('RGB')
        buffer     = io.BytesIO()
        image.save(buffer, 'JPEG', quality=quality)
        buffer.seek(0)
        temp_image = Image.open(buffer).copy()
        ela        = ImageChops.difference(image, temp_image)
        extrema    = ela.getextrema()
        max_diff   = max([ex[1] for ex in extrema])
        max_diff   = max_diff if max_diff != 0 else 1
        scale      = 255.0 / max_diff
        ela        = ImageEnhance.Brightness(ela).enhance(scale)
        return np.array(ela)

    # Load from RAW images not ELA maps
    CASIA_RAW_AU = r"D:\Insurance_fraud_detection\data\raw\casia\CASIA2\Au"
    CASIA_RAW_TP = r"D:\Insurance_fraud_detection\data\raw\casia\CASIA2\Tp"

    def load_images_from_folder(folder, label, limit=300):
        image_list, label_list = [], []
        valid_ext = ('.jpg', '.jpeg', '.png', '.tif', '.bmp')
        files = [f for f in os.listdir(folder)
                 if f.lower().endswith(valid_ext)][:limit]
        print(f"Loading {len(files)} images from "
              f"{os.path.basename(folder)}...")

        for i, filename in enumerate(files):
            path = os.path.join(folder, filename)
            try:
                ela_array = convert_to_ela(path)
                ela_array = cv2.resize(ela_array, (224, 224))
                img       = transforms.ToTensor()(
                            Image.fromarray(ela_array))
                image_list.append(img)
                label_list.append(label)
            except Exception as e:
                pass
            if i % 100 == 0:
                print(f"  Loaded {i}/{len(files)}...")
        return image_list, label_list

    au_imgs, au_labels = load_images_from_folder(CASIA_RAW_AU, 0, limit=300)
    tp_imgs, tp_labels = load_images_from_folder(CASIA_RAW_TP, 1, limit=300)

    all_imgs   = au_imgs   + tp_imgs
    all_labels = au_labels + tp_labels
    print(f"Total images: {len(all_imgs)}")

    y_true, y_pred_prob = [], []
    BATCH = 16

    print("Running inference...")
    with torch.no_grad():
        for i in range(0, len(all_imgs), BATCH):
            batch  = torch.stack(all_imgs[i:i+BATCH]).to(device)
            output = model(batch)
            probs  = torch.softmax(output, dim=1)[:, 1]
            y_pred_prob.extend(probs.cpu().numpy().tolist())
            y_true.extend(all_labels[i:i+BATCH])
            print(f"  Batch {i//BATCH + 1}/{len(all_imgs)//BATCH}...")

    y_true      = np.array(y_true)
    y_pred_prob = np.array(y_pred_prob)
    y_pred      = (y_pred_prob >= 0.5).astype(int)

    print(classification_report(y_true, y_pred,
          target_names=['Authentic', 'Tampered']))

    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc     = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='teal', label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Forgery Detection — ROC Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'forgery_roc.png'))
    plt.close()
    print(f"ROC AUC : {roc_auc:.4f}")

    cm   = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm,
           display_labels=['Authentic', 'Tampered'])
    disp.plot(cmap='Blues')
    plt.title('Forgery Detection — Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'forgery_cm.png'))
    plt.close()
    print("Forgery plots saved!")


# ── 2. Damage Model Evaluation (TensorFlow) ───────────────────────────────────

def evaluate_damage_model():
    print("\n── Evaluating Damage Severity Model ──")

    BATCH_SIZE   = 16
    te_paths, te_sev = load_split("CarDD-TE")
    test_ds = make_dataset(te_paths, te_sev)\
              .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    model   = tf.keras.models.load_model(DAMAGE_MODEL)
    results = model.evaluate(test_ds, verbose=1)
    print(f"Test MSE : {results[0]:.4f}")
    print(f"Test MAE : {results[1]:.4f}")

    # Predicted vs Actual scatter plot
    y_true, y_pred = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_pred.extend(preds.flatten().tolist())
        y_true.extend(labels.numpy().tolist())

    plt.figure(figsize=(6, 5))
    plt.scatter(y_true, y_pred, alpha=0.4, color='teal')
    plt.plot([0, 1], [0, 1], 'r--', label='Perfect Prediction')
    plt.xlabel('Actual Severity')
    plt.ylabel('Predicted Severity')
    plt.title('Damage Severity — Predicted vs Actual')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'damage_scatter.png'))
    plt.close()
    print("Damage plots saved!")


# ── 3. Fraud Scorer Evaluation ────────────────────────────────────────────────

def evaluate_fraud_scorer():
    print("\n── Evaluating Fraud Risk Scorer ──")

    clf          = joblib.load(SCORER_MODEL)
    X, y         = generate_synthetic_data(n_samples=1000)
    y_pred       = clf.predict(X)
    y_pred_prob  = clf.predict_proba(X)[:, 1]

    print(classification_report(y, y_pred,
          target_names=['Legitimate', 'Fraud']))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y, y_pred_prob)
    roc_auc     = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='navy',
             label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Fraud Scorer — ROC Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'scorer_roc.png'))
    plt.close()

    # Feature Importance
    feature_names = ['Tampering', 'Severity', 'Claimed',
                     'Estimated', 'Cost Gap', 'Duplicate']
    importances   = clf.feature_importances_

    plt.figure(figsize=(7, 4))
    plt.barh(feature_names, importances, color='teal')
    plt.xlabel('Importance')
    plt.title('Fraud Scorer — Feature Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'scorer_features.png'))
    plt.close()
    print(f"Scorer AUC  : {roc_auc:.4f}")
    print("Scorer plots saved!")


# ── 4. Summary Report ─────────────────────────────────────────────────────────

def print_summary():
    print("\n" + "="*50)
    print("       COMPLETE EVALUATION SUMMARY")
    print("="*50)
    print("Forgery Model  : ResNet18 (PyTorch) on CASIA v2.0")
    print("Damage Model   : ResNet50 (TensorFlow) on CarDD_SOD")
    print("Fraud Scorer   : Gradient Boosting (Scikit-learn)")
    print("="*50)
    print(f"All plots saved to:\n{RESULTS_DIR}")
    print("="*50)


if __name__ == "__main__":
    evaluate_forgery_model()
    evaluate_damage_model()
    evaluate_fraud_scorer()
    print_summary()
    print("\nAll evaluations complete!")