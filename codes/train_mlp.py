# Retrain MLP to capture training history for comparison plots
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

mlp_model = nn.models.Model_MLP([784, 600, 10], 'ReLU', [1e-4, 1e-4])
optimizer = nn.optimizer.SGD(init_lr=0.06, model=mlp_model)
scheduler = nn.lr_scheduler.MultiStepLR(optimizer=optimizer, milestones=[800, 2400, 4000], gamma=0.5)
loss_fn = nn.op.MultiCrossEntropyLoss(model=mlp_model, max_classes=10)

runner = nn.runner.RunnerM(mlp_model, optimizer, nn.metric.accuracy, loss_fn, scheduler=scheduler)
runner.train([train_imgs, train_labs], [valid_imgs, valid_labs],
             num_epochs=5, log_iters=100, eval_iters=300,
             save_dir=r'.\best_models')

print(f"\nMLP Training complete. Best val accuracy: {runner.best_score:.4f}")

with open(r'.\best_models\training_history.pickle', 'wb') as f:
    pickle.dump({
        'train_loss': runner.train_loss,
        'dev_loss': runner.dev_loss,
        'train_scores': runner.train_scores,
        'dev_scores': runner.dev_scores,
        'best_score': runner.best_score
    }, f)

# Test set evaluation
test_images_path = r'.\dataset\MNIST\t10k-images-idx3-ubyte.gz'
test_labels_path = r'.\dataset\MNIST\t10k-labels-idx1-ubyte.gz'

with gzip.open(test_images_path, 'rb') as f:
    magic, num, rows, cols = unpack('>4I', f.read(16))
    test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28)

with gzip.open(test_labels_path, 'rb') as f:
    magic, num = unpack('>2I', f.read(8))
    test_labs = np.frombuffer(f.read(), dtype=np.uint8)

test_imgs = test_imgs / test_imgs.max()
test_logits = mlp_model(test_imgs)
test_acc = nn.metric.accuracy(test_logits, test_labs)
print(f"MLP Test accuracy: {test_acc:.4f}")
