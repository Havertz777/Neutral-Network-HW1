# Weight visualization: shows learned features from the first layer as 28x28 images
# and the second layer weights as a heatmap.

import mynn as nn
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle
import os

# Try loading best model, fall back to saved_models
model_path = r'.\best_models\best_model.pickle'
if not os.path.exists(model_path):
    model_path = r'.\saved_models\best_model_1.pickle'

model = nn.models.Model_MLP()
model.load_model(model_path)

# Extract weight matrices from Linear layers
mats = []
for layer in model.layers:
    if layer.optimizable:
        mats.append(layer.params['W'])

# mats[0]: [784, hidden_dim] — first layer weights
# mats[1]: [hidden_dim, 10] — second layer weights

# --- Figure 1: First layer weights as 28x28 images ---
n_neurons = min(60, mats[0].shape[1])
n_cols = 10
n_rows = int(np.ceil(n_neurons / n_cols))

fig1, axes1 = plt.subplots(n_rows, n_cols, figsize=(12, n_rows * 1.2))
fig1.suptitle('First Layer Weights (28x28 templates for each hidden neuron)', fontsize=14)
axes1 = np.atleast_1d(axes1).reshape(-1)

for i in range(n_neurons):
    w = mats[0].T[i].reshape(28, 28)
    axes1[i].matshow(w, cmap='seismic', aspect='auto')
    axes1[i].set_xticks([])
    axes1[i].set_yticks([])
for i in range(n_neurons, len(axes1)):
    axes1[i].axis('off')

fig1.tight_layout()
fig1.savefig(r'.\figs\first_layer_weights.png', dpi=150)
print(f"First layer weights saved to .\\figs\\first_layer_weights.png")

# --- Figure 2: Second layer weights as heatmap ---
fig2, ax2 = plt.subplots(figsize=(10, 6))
im = ax2.matshow(mats[1].T, cmap='seismic', aspect='auto')
ax2.set_title('Second Layer Weights (hidden → class connections)', fontsize=14)
ax2.set_xlabel('Hidden Neuron Index')
ax2.set_ylabel('Class Label (0-9)')
fig2.colorbar(im, ax=ax2)
fig2.tight_layout()
fig2.savefig(r'.\figs\second_layer_weights.png', dpi=150)
print(f"Second layer weights saved to .\\figs\\second_layer_weights.png")

# --- Figure 3: Weight distribution histograms ---
fig3, axes3 = plt.subplots(1, 2, figsize=(12, 4))
axes3[0].hist(mats[0].flatten(), bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes3[0].set_title('First Layer Weight Distribution')
axes3[0].set_xlabel('Weight Value')
axes3[0].set_ylabel('Frequency')

axes3[1].hist(mats[1].flatten(), bins=50, color='coral', edgecolor='white', alpha=0.8)
axes3[1].set_title('Second Layer Weight Distribution')
axes3[1].set_xlabel('Weight Value')
axes3[1].set_ylabel('Frequency')

fig3.tight_layout()
fig3.savefig(r'.\figs\weight_distributions.png', dpi=150)
print(f"Weight distributions saved to .\\figs\\weight_distributions.png")

plt.show()
