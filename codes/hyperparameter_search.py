# Hyperparameter search for MNIST MLP
# Tests: learning rates, hidden layer sizes, batch sizes

import mynn as nn
import numpy as np
from struct import unpack
import gzip
import os
import itertools

np.random.seed(309)

train_images_path = r'.\dataset\MNIST\train-images-idx3-ubyte.gz'
train_labels_path = r'.\dataset\MNIST\train-labels-idx1-ubyte.gz'

with gzip.open(train_images_path, 'rb') as f:
    magic, num, rows, cols = unpack('>4I', f.read(16))
    train_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28)

with gzip.open(train_labels_path, 'rb') as f:
    magic, num = unpack('>2I', f.read(8))
    train_labs = np.frombuffer(f.read(), dtype=np.uint8)

idx = np.random.permutation(np.arange(num))
train_imgs = train_imgs[idx]
train_labs = train_labs[idx]
valid_imgs = train_imgs[:10000]
valid_labs = train_labs[:10000]
train_imgs = train_imgs[10000:]
train_labs = train_labs[10000:]

train_imgs = train_imgs / train_imgs.max()
valid_imgs = valid_imgs / valid_imgs.max()

# Search space
lr_list = [0.01, 0.05, 0.1, 0.2]
hidden_dims = [256, 512]
batch_sizes = [32, 64]

results = []

for lr, hidden_dim, batch_size in itertools.product(lr_list, hidden_dims, batch_sizes):
    print(f"\n{'='*60}")
    print(f"Testing: lr={lr}, hidden={hidden_dim}, batch={batch_size}")
    print('='*60)

    linear_model = nn.models.Model_MLP(
        [train_imgs.shape[-1], hidden_dim, 10],
        'ReLU',
        [1e-4, 1e-4]
    )
    optimizer = nn.optimizer.SGD(init_lr=lr, model=linear_model)
    scheduler = nn.lr_scheduler.MultiStepLR(
        optimizer=optimizer, milestones=[400, 1200], gamma=0.5
    )
    loss_fn = nn.op.MultiCrossEntropyLoss(model=linear_model, max_classes=train_labs.max()+1)

    runner = nn.runner.RunnerM(linear_model, optimizer, nn.metric.accuracy, loss_fn,
                                batch_size=batch_size, scheduler=scheduler)

    runner.train([train_imgs, train_labs], [valid_imgs, valid_labs],
                 num_epochs=3, log_iters=500, eval_iters=500,
                 save_dir=r'.\best_models')

    results.append({
        'lr': lr,
        'hidden_dim': hidden_dim,
        'batch_size': batch_size,
        'best_score': runner.best_score
    })
    print(f"--> Best val accuracy: {runner.best_score:.4f}")

# Print summary
print("\n" + "="*60)
print("HYPERPARAMETER SEARCH RESULTS (sorted by best accuracy)")
print("="*60)
results.sort(key=lambda x: x['best_score'], reverse=True)
for r in results:
    print(f"lr={r['lr']:.3f}, hidden={r['hidden_dim']:4d}, batch={r['batch_size']:3d}  -->  acc={r['best_score']:.4f}")

best = results[0]
print(f"\nBest config: lr={best['lr']}, hidden_dim={best['hidden_dim']}, batch_size={best['batch_size']}")
print(f"Best accuracy: {best['best_score']:.4f}")
