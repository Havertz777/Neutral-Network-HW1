# Generate comparison figures: learning curves, confusion matrices, model comparison
import mynn as nn
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import matplotlib
import pickle
import os

# Use a style that supports Chinese characters
matplotlib.rcParams['font.size'] = 10

np.random.seed(309)

# Load test data
test_images_path = r'.\dataset\MNIST\t10k-images-idx3-ubyte.gz'
test_labels_path = r'.\dataset\MNIST\t10k-labels-idx1-ubyte.gz'

with gzip.open(test_images_path, 'rb') as f:
    magic, num, rows, cols = unpack('>4I', f.read(16))
    test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28)

with gzip.open(test_labels_path, 'rb') as f:
    magic, num = unpack('>2I', f.read(8))
    test_labs = np.frombuffer(f.read(), dtype=np.uint8)

test_imgs_norm = test_imgs / test_imgs.max()

def confusion_matrix(logits, labels, num_classes=10):
    preds = np.argmax(logits, axis=1)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    return cm

def plot_confusion_matrix(cm, ax, title, normalize=True):
    if normalize:
        cm_disp = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)
    else:
        cm_disp = cm
    im = ax.matshow(cm_disp, cmap='Blues', vmin=0, vmax=1)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if normalize:
                text = f'{cm_disp[i,j]:.2f}' if cm_disp[i,j] > 0.5 else f'{cm_disp[i,j]:.1f}'
            else:
                text = str(cm[i, j])
            ax.text(j, i, text, ha='center', va='center',
                    color='white' if cm_disp[i, j] > 0.5 else 'black', fontsize=7)
    return im

# ============================================================
# 1. Confusion Matrices
# ============================================================
print("Generating confusion matrices...")

# MLP
mlp_model = nn.models.Model_MLP()
mlp_model.load_model(r'.\best_models\best_model.pickle')
mlp_logits = mlp_model(test_imgs_norm)
mlp_cm = confusion_matrix(mlp_logits, test_labs)
mlp_acc = nn.metric.accuracy(mlp_logits, test_labs)

# CNN
cnn_model = nn.models.Model_CNN()
cnn_model.load_model(r'.\best_models_cnn\best_model.pickle')
cnn_logits = cnn_model(test_imgs_norm)
cnn_cm = confusion_matrix(cnn_logits, test_labs)
cnn_acc = nn.metric.accuracy(cnn_logits, test_labs)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
cm1 = plot_confusion_matrix(mlp_cm, axes[0], f'MLP Confusion Matrix (Acc={mlp_acc:.2%})')
cm2 = plot_confusion_matrix(cnn_cm, axes[1], f'CNN Confusion Matrix (Acc={cnn_acc:.2%})')
fig.colorbar(cm2, ax=axes, shrink=0.8)
plt.tight_layout()
plt.savefig(r'.\figs\confusion_matrices.png', dpi=150)
print(f"Confusion matrices saved. MLP={mlp_acc:.4f}, CNN={cnn_acc:.4f}")

# ============================================================
# 2. Comparison Learning Curves
# ============================================================
print("Generating comparison learning curves...")

mlp_hist_path = r'.\best_models\training_history.pickle'
cnn_hist_path = r'.\best_models_cnn\training_history.pickle'

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

if os.path.exists(mlp_hist_path):
    with open(mlp_hist_path, 'rb') as f:
        mlp_hist = pickle.load(f)

    axes[0, 0].plot(mlp_hist['train_loss'], color='#4A90D9', alpha=0.7, linewidth=0.5, label='MLP Train')
    axes[0, 0].plot(mlp_hist['dev_loss'], color='#4A90D9', linestyle='--', linewidth=1.5, label='MLP Dev')
    axes[0, 1].plot(mlp_hist['train_scores'], color='#4A90D9', alpha=0.7, linewidth=0.5, label='MLP Train')
    axes[0, 1].plot(mlp_hist['dev_scores'], color='#4A90D9', linestyle='--', linewidth=1.5, label='MLP Dev')

if os.path.exists(cnn_hist_path):
    with open(cnn_hist_path, 'rb') as f:
        cnn_hist = pickle.load(f)

    axes[0, 0].plot(cnn_hist['train_loss'], color='#D94A4A', alpha=0.7, linewidth=0.5, label='CNN Train')
    axes[0, 0].plot(cnn_hist['dev_loss'], color='#D94A4A', linestyle='--', linewidth=1.5, label='CNN Dev')
    axes[0, 1].plot(cnn_hist['train_scores'], color='#D94A4A', alpha=0.7, linewidth=0.5, label='CNN Train')
    axes[0, 1].plot(cnn_hist['dev_scores'], color='#D94A4A', linestyle='--', linewidth=1.5, label='CNN Dev')

axes[0, 0].set_xlabel('Iteration')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Loss Curves Comparison')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].set_xlabel('Iteration')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].set_title('Accuracy Curves Comparison')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Per-class accuracy comparison
def per_class_accuracy(cm):
    diag = np.diag(cm)
    total = cm.sum(axis=1)
    total[total == 0] = 1
    return diag / total

mlp_pca = per_class_accuracy(mlp_cm)
cnn_pca = per_class_accuracy(cnn_cm)

x = np.arange(10)
width = 0.35
axes[1, 0].bar(x - width/2, mlp_pca, width, color='#4A90D9', label='MLP', alpha=0.85)
axes[1, 0].bar(x + width/2, cnn_pca, width, color='#D94A4A', label='CNN', alpha=0.85)
axes[1, 0].set_xlabel('Digit Class')
axes[1, 0].set_ylabel('Accuracy')
axes[1, 0].set_title('Per-Class Accuracy Comparison')
axes[1, 0].set_xticks(x)
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3, axis='y')

# Summary comparison bar chart
metrics = ['Test Accuracy', 'Best Val Accuracy']
mlp_vals = [mlp_acc, mlp_hist['best_score'] if os.path.exists(mlp_hist_path) else 0]
cnn_vals = [cnn_acc, cnn_hist['best_score'] if os.path.exists(cnn_hist_path) else 0]

x2 = np.arange(len(metrics))
axes[1, 1].bar(x2 - width/2, mlp_vals, width, color='#4A90D9', label='MLP', alpha=0.85)
axes[1, 1].bar(x2 + width/2, cnn_vals, width, color='#D94A4A', label='CNN', alpha=0.85)
axes[1, 1].set_ylabel('Accuracy')
axes[1, 1].set_title('Performance Summary')
axes[1, 1].set_xticks(x2)
axes[1, 1].set_xticklabels(metrics)
axes[1, 1].legend()
for i, (mv, cv) in enumerate(zip(mlp_vals, cnn_vals)):
    axes[1, 1].text(i - width/2, mv + 0.005, f'{mv:.3f}', ha='center', fontsize=9)
    axes[1, 1].text(i + width/2, cv + 0.005, f'{cv:.3f}', ha='center', fontsize=9)

fig.suptitle('MLP vs CNN: Comprehensive Comparison', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(r'.\figs\comparison_curves.png', dpi=150)
print("Comparison curves saved.")

# ============================================================
# 3. Separate MLP Training Curves (for report)
# ============================================================
if os.path.exists(mlp_hist_path):
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4))

    mlp_x = np.arange(len(mlp_hist['train_loss']))
    dev_mask = ~np.isnan(np.array(mlp_hist['dev_loss'], dtype=np.float64))
    dev_x = np.arange(len(mlp_hist['dev_loss']))[dev_mask]

    axes2[0].plot(mlp_x, mlp_hist['train_loss'], color='#4A90D9', alpha=0.6, linewidth=0.5, label='Train Loss')
    axes2[0].plot(dev_x, np.array(mlp_hist['dev_loss'])[dev_mask], color='#D94A4A', linewidth=1.5, label='Dev Loss')
    axes2[0].set_xlabel('Iteration')
    axes2[0].set_ylabel('Loss')
    axes2[0].set_title('MLP Loss')
    axes2[0].legend()
    axes2[0].grid(True, alpha=0.3)

    axes2[1].plot(mlp_x, mlp_hist['train_scores'], color='#4A90D9', alpha=0.6, linewidth=0.5, label='Train Accuracy')
    axes2[1].plot(dev_x, np.array(mlp_hist['dev_scores'])[dev_mask], color='#D94A4A', linewidth=1.5, label='Dev Accuracy')
    axes2[1].set_xlabel('Iteration')
    axes2[1].set_ylabel('Accuracy')
    axes2[1].set_title('MLP Accuracy')
    axes2[1].legend()
    axes2[1].grid(True, alpha=0.3)

    fig2.suptitle('MLP (784-600-10) Training Curves', fontweight='bold')
    plt.tight_layout()
    plt.savefig(r'.\figs\training_curves.png', dpi=150)
    print("MLP training curves saved.")

plt.show()
