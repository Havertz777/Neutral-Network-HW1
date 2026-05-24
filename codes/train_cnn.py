# Train CNN model on MNIST and compare with MLP baseline
import mynn as nn
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle
import os

np.random.seed(309)

train_images_path = r'.\dataset\MNIST\train-images-idx3-ubyte.gz'
train_labels_path = r'.\dataset\MNIST\train-labels-idx1-ubyte.gz'

with gzip.open(train_images_path, 'rb') as f:
    magic, num, rows, cols = unpack('>4I', f.read(16))
    train_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28)

with gzip.open(train_labels_path, 'rb') as f:
    magic, num = unpack('>2I', f.read(8))
    train_labs = np.frombuffer(f.read(), dtype=np.uint8)

# Load saved index to use the same train/val split as MLP
if os.path.exists('idx.pickle'):
    with open('idx.pickle', 'rb') as f:
        idx = pickle.load(f)
else:
    idx = np.random.permutation(np.arange(num))

train_imgs = train_imgs[idx]
train_labs = train_labs[idx]
valid_imgs = train_imgs[:10000]
valid_labs = train_labs[:10000]
train_imgs = train_imgs[10000:]
train_labs = train_labs[10000:]

train_imgs = train_imgs / train_imgs.max()
valid_imgs = valid_imgs / valid_imgs.max()

# Build CNN model
cnn_model = nn.models.Model_CNN()

# Use SGD with momentum schedule
optimizer = nn.optimizer.SGD(init_lr=0.03, model=cnn_model)
scheduler = nn.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[600, 1800, 3000], gamma=0.5)
loss_fn = nn.op.MultiCrossEntropyLoss(model=cnn_model, max_classes=10)

runner = nn.runner.RunnerM(cnn_model, optimizer, nn.metric.accuracy, loss_fn, scheduler=scheduler)
runner.train([train_imgs, train_labs], [valid_imgs, valid_labs],
             num_epochs=3, log_iters=100, eval_iters=300,
             save_dir=r'.\best_models_cnn')

print(f"\nCNN Training complete. Best val accuracy: {runner.best_score:.4f}")

# Save training history for later comparison
with open(r'.\best_models_cnn\training_history.pickle', 'wb') as f:
    pickle.dump({
        'train_loss': runner.train_loss,
        'dev_loss': runner.dev_loss,
        'train_scores': runner.train_scores,
        'dev_scores': runner.dev_scores,
        'best_score': runner.best_score
    }, f)

# Quick test set evaluation
test_images_path = r'.\dataset\MNIST\t10k-images-idx3-ubyte.gz'
test_labels_path = r'.\dataset\MNIST\t10k-labels-idx1-ubyte.gz'

with gzip.open(test_images_path, 'rb') as f:
    magic, num, rows, cols = unpack('>4I', f.read(16))
    test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28)

with gzip.open(test_labels_path, 'rb') as f:
    magic, num = unpack('>2I', f.read(8))
    test_labs = np.frombuffer(f.read(), dtype=np.uint8)

test_imgs = test_imgs / test_imgs.max()
test_logits = cnn_model(test_imgs)
test_acc = nn.metric.accuracy(test_logits, test_labs)
print(f"CNN Test accuracy: {test_acc:.4f}")

# Plot training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('CNN Training Curves', fontsize=14)

axes[0].plot(runner.train_loss, color='#4A90D9', label='Train Loss')
axes[0].plot(runner.dev_loss, color='#D94A4A', linestyle='--', label='Dev Loss')
axes[0].set_xlabel('Iteration')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].set_title('Loss Curves')

axes[1].plot(runner.train_scores, color='#4A90D9', label='Train Accuracy')
axes[1].plot(runner.dev_scores, color='#D94A4A', linestyle='--', label='Dev Accuracy')
axes[1].set_xlabel('Iteration')
axes[1].set_ylabel('Accuracy')
axes[1].legend()
axes[1].set_title('Accuracy Curves')

plt.tight_layout()
plt.savefig(r'.\figs\cnn_training_curves.png', dpi=150)
print("CNN training curves saved to .\\figs\\cnn_training_curves.png")
plt.show()
