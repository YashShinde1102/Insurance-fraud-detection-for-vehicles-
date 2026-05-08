'''# Run this as a standalone script: check_data.py
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

Au_DIR = r"D:\Insurance_fraud_detection\data\raw\casia\CASIA2\Au"
Tp_DIR = r"D:\Insurance_fraud_detection\data\raw\casia\CASIA2\Tp"

def check_images(folder, label, n=5):
    files = [f for f in os.listdir(folder) if not f.startswith('.')][:n]
    print(f"\n[{label}] Sample files: {files}")
    for f in files:
        path = os.path.join(folder, f)
        img  = np.array(Image.open(path).convert('RGB'))
        print(f"  {f} → shape={img.shape} mean={img.mean():.1f} std={img.std():.1f}")
    return files

au_files = check_images(Au_DIR, 'AUTHENTIC')
tp_files = check_images(Tp_DIR, 'TAMPERED')

# Visual check — plot side by side
fig, axes = plt.subplots(2, 5, figsize=(20, 8))
for i, f in enumerate(os.listdir(Au_DIR)[:5]):
    img = Image.open(os.path.join(Au_DIR, f)).convert('RGB')
    axes[0, i].imshow(img)
    axes[0, i].set_title(f'AUTH: {f[:15]}')
    axes[0, i].axis('off')

for i, f in enumerate(os.listdir(Tp_DIR)[:5]):
    img = Image.open(os.path.join(Tp_DIR, f)).convert('RGB')
    axes[1, i].imshow(img)
    axes[1, i].set_title(f'TAMP: {f[:15]}')
    axes[1, i].axis('off')

plt.tight_layout()
plt.savefig('data_check.png', dpi=100)
plt.show()
print("\nSaved: data_check.png — open this and tell me what the images look like")
'''

print("hello system is printing")