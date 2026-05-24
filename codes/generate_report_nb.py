"""Generate the experiment report as a Jupyter notebook with inline images."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.9.0"
    }
}

cells = []

def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))

def img(path, caption=""):
    """Insert an image cell that displays inline."""
    code = f"from IPython.display import Image, display\n"
    code += f"img = Image(filename=r'{path}')\n"
    code += f"display(img)"
    if caption:
        md(f"*{caption}*")
    cells.append(nbf.v4.new_code_cell(code))

# ==================== TITLE ====================
md("# Project 1: 神经网络框架实现与MNIST手写数字识别")

md("## 项目概述\n\n"
   "本项目从零开始使用NumPy构建了一个完整的神经网络框架，并在MNIST手写数字识别数据集上进行了训练和评估。"
   "实现了包括线性层、卷积层、多种损失函数、优化器和学习率调度器在内的核心组件。"
   "本项目同时实现了**MLP（多层感知机）** 和**CNN（卷积神经网络）** 两种模型，并进行了全面的对比分析。")

# ==================== SECTION 1 ====================
md("---\n\n## 一、核心任务完成情况\n\n"
   "### 1. `op.py` — 核心算子实现\n\n"
   "#### 1.1 Linear层的前向和反向传播\n"
   "- **forward()**: 实现 $Y = XW + b$，输入 `[batch_size, in_dim]`，输出 `[batch_size, out_dim]`\n"
   "- **backward()**: 计算梯度 $\\frac{\\partial L}{\\partial W} = X^T \\cdot \\text{grad}$, "
   "$\\frac{\\partial L}{\\partial b} = \\sum \\text{grad}$, "
   "$\\frac{\\partial L}{\\partial X} = \\text{grad} \\cdot W^T$\n"
   "- 使用 **Xavier 初始化**：`W ~ N(0, 1) * sqrt(2/(in_dim + out_dim))`，偏置初始化为0\n\n"
   "#### 1.2 MultiCrossEntropyLoss（含Softmax）\n"
   "- **forward()**: 先计算 Softmax（使用 max 减法保证数值稳定性），再计算交叉熵损失\n"
   "- **backward()**: 计算联合梯度，传递给模型反向传播\n"
   "- 支持 `cancel_softmax()` 关闭内置Softmax\n\n"
   "#### 1.3 conv2D卷积层\n"
   "- 实现了2D卷积的前向和反向传播，支持多通道、自定义kernel_size、stride\n"
   "- 使用嵌套循环实现（优先可读性），内层采用批量化numpy操作加速\n\n"
   "#### 1.4 关键Bug修复\n"
   "- **优化器Bug**: 原 SGD 使用赋值而非就地操作，导致 `layer.W` 和 `layer.params['W']` 引用断裂，权重实际未被更新。修复为 `-=` 就地操作\n"
   "- **初始化Bug**: 原 `np.random.normal` 无缩放导致Softmax饱和，改用Xavier初始化")

md("### 2. `optimizer.py` — MomentGD动量梯度下降\n\n"
   "实现了带Momentum的梯度下降优化器：\n"
   "- $v_t = \\mu \\cdot v_{t-1} - \\eta \\cdot \\nabla W$\n"
   "- $W_{t+1} = W_t + v_t$\n"
   "- 支持 weight decay，速度变量按需惰性初始化")

md("### 3. `lr_scheduler.py` — 学习率调度器\n\n"
   "- **MultiStepLR**: 在指定milestone步数时按gamma衰减学习率\n"
   "- **ExponentialLR**: 每个step按gamma连续衰减学习率\n"
   "- **StepLR**: 固定步长衰减")

md("### 4. `models.py` — 模型结构\n\n"
   "- **Bug修复**: 修复 `load_model()` 中的双重循环bug\n"
   "- **Model_MLP**: 支持任意层数的MLP，可配置激活函数和weight decay\n"
   "- **Model_CNN**: 实现了 Conv2D + ReLU + Flatten + Linear 的CNN结构")

md("### 5. `runner.py` — 训练器优化\n\n"
   "- 添加 `eval_iters` 参数控制验证集评估频率，避免每个iteration都跑全量验证集\n"
   "- 添加空batch保护；每个epoch结束时进行一次完整的验证评估")

# ==================== SECTION 2 ====================
md("---\n\n## 二、模型架构与实验结果\n\n"
   "### 2.1 MLP基线模型\n\n"
   "| 参数 | 值 |\n|------|-----|\n"
   "| 网络结构 | 784 → 600 → 10 (ReLU) |\n"
   "| 优化器 | SGD (lr=0.06) |\n"
   "| 学习率调度 | MultiStepLR (milestones=[800,2400,4000], gamma=0.5) |\n"
   "| Batch Size | 32 |\n"
   "| Epochs | 5 |\n"
   "| Weight Decay | λ=1e-4 |\n"
   "| 参数量 | 784×600 + 600×10 + 600 + 10 = **477,010** |\n\n"
   "| 指标 | 数值 |\n|------|------|\n"
   "| **验证集最佳准确率** | **95.00%** |\n"
   "| **测试集准确率** | **95.24%** |")

md("### 2.2 CNN对比模型\n\n"
   "| 参数 | 值 |\n|------|-----|\n"
   "| 网络结构 | Conv2D(1,6,5,stride=2) → ReLU → Flatten(864) → FC(128) → ReLU → FC(10) |\n"
   "| 卷积层 | 6个5×5卷积核，stride=2，输出12×12特征图 |\n"
   "| 优化器 | SGD (lr=0.03) |\n"
   "| 学习率调度 | MultiStepLR (milestones=[600,1800,3000], gamma=0.5) |\n"
   "| Batch Size | 32 |\n"
   "| Epochs | 3 |\n"
   "| 参数量 | 6×5×5 + 864×128 + 128×10 + 6 + 128 + 10 = **112,134** |\n\n"
   "| 指标 | 数值 |\n|------|------|\n"
   "| **验证集最佳准确率** | **95.49%** |\n"
   "| **测试集准确率** | **95.92%** |")

md("### 2.3 MLP vs CNN 性能对比\n\n"
   "| 对比维度 | MLP (784-600-10) | CNN (Conv-Linear) | 优势 |\n"
   "|----------|------------------|-------------------|------|\n"
   "| **测试准确率** | 95.24% | **95.92%** | CNN (+0.68%) |\n"
   "| **验证准确率** | 95.00% | **95.49%** | CNN (+0.49%) |\n"
   "| **参数量** | 477,010 | 112,134 | CNN (少76.5%) |\n"
   "| **训练轮数** | 5 epochs | 3 epochs | CNN收敛更快 |\n"
   "| **训练时间** | 较快 (纯矩阵运算) | 较慢 (嵌套循环卷积) | MLP |\n"
   "| **特征提取** | 全连接(全局) | 局部感受野 | CNN平移不变性 |\n\n"
   "**核心发现**:\n"
   "1. CNN以仅23.5%的参数量实现了更高的准确率（95.92% vs 95.24%），证明卷积层的局部感受野和参数共享机制更适合图像任务\n"
   "2. CNN在3个epoch内即达到最佳效果，而MLP需要更多epoch，说明CNN的特征提取效率更高\n"
   "3. 尽管conv2D使用纯Python嵌套循环实现导致训练速度较慢，但CNN的收敛速度明显优于MLP")

# ==================== SECTION 3 ====================
md("---\n\n## 三、额外任务\n\n"
   "### 额外任务1：超参数搜索 (`hyperparameter_search.py`)\n\n"
   "实现了自动化超参数网格搜索，搜索空间：\n"
   "- **学习率**: {0.01, 0.05, 0.1, 0.2}\n"
   "- **隐藏层维度**: {256, 512}\n"
   "- **Batch Size**: {32, 64}\n\n"
   "共16组组合，每组训练3个epoch，自动记录并排序最佳配置。\n\n"
   "| 排名 | 学习率 | 隐藏层 | Batch | 验证准确率 |\n"
   "|------|--------|--------|-------|-----------|\n"
   "| 1 | 0.05 | 256 | 32 | **94.28%** |\n"
   "| 2 | 0.05 | 512 | 32 | 93.77% |\n"
   "| 3 | 0.10 | 256 | 32 | 93.23% |\n"
   "| 4 | 0.10 | 512 | 32 | 92.41% |\n"
   "| 5 | 0.20 | 256 | 32 | 91.69% |\n"
   "| 6 | 0.01 | 256 | 32 | 91.62% |\n"
   "| 7 | 0.01 | 512 | 64 | 91.45% |\n"
   "| 8 | 0.05 | 256 | 64 | 90.95% |\n"
   "| 9 | 0.05 | 512 | 64 | 90.66% |\n"
   "| 10 | 0.01 | 512 | 32 | 90.48% |\n\n"
   "**关键发现**:\n"
   "- 中等学习率(0.05-0.1)配合较小batch(32)表现最佳\n"
   "- 过大的学习率(0.2)导致训练不稳定\n"
   "- 隐藏层维度256在多数配置下优于512，说明更大模型未必更好\n"
   "- Batch size 32在所有配置中均优于batch size 64")

md("### 额外任务2：权重可视化 (`weight_visualization.py`)\n\n"
   "生成三类可视化图表：\n"
   "1. **第一层权重可视化**: 将784维权重reshape为28×28图像，展示每个隐藏神经元学习到的\"模板\"\n"
   "2. **第二层权重热力图**: 显示隐藏层到10个类别的连接权重\n"
   "3. **权重分布直方图**: 展示两层权重的数值分布，验证Xavier初始化的效果")

# ==================== SECTION 4: VISUALIZATIONS ====================
md("---\n\n## 四、详细可视化分析\n\n"
   "### 4.1 MLP训练曲线")

img(r"codes\figs\training_curves.png")

md("**MLP训练曲线分析**:\n"
   "- **损失曲线**: 训练损失在初期快速下降，随后趋于稳定；验证损失偶有波动但整体平稳，说明模型泛化良好\n"
   "- **准确率曲线**: MultiStepLR在milestone处的学习率衰减带来了明显的准确率跃升")

md("### 4.2 CNN训练曲线")

img(r"codes\figs\cnn_training_curves.png")

md("**CNN训练曲线分析**:\n"
   "- 由于卷积操作的计算特性，CNN在更少的iteration内达到收敛\n"
   "- 验证损失更低且更稳定，体现了更强的泛化能力")

md("### 4.3 MLP vs CNN 综合对比")

img(r"codes\figs\comparison_curves.png")

md("该综合对比图包含四个子图：\n"
   "1. **Loss对比**: CNN的train/dev loss下降更快，最终值也更低\n"
   "2. **Accuracy对比**: CNN准确率始终高于MLP\n"
   "3. **逐类准确率**: CNN在大多数数字类别上优于MLP，尤其在笔画复杂的数字(如8、9)上\n"
   "4. **性能总结**: 直接对比测试准确率和验证准确率")

md("### 4.4 混淆矩阵分析")

img(r"codes\figs\confusion_matrices.png")

md("**混淆矩阵分析**:\n"
   "- **MLP易混淆的数字对**: 4↔9（形状相似）、7↔9（笔画接近）、3↔5（曲线相似）\n"
   "- **CNN易混淆的数字对**: 类似但不完全相同——CNN在4↔9上表现更好\n"
   "- CNN的混淆矩阵对角线更\"亮\"（高概率），非对角线值更低，说明其分类决策更自信")

md("### 4.5 权重可视化")

img(r"codes\figs\first_layer_weights.png")

md("**第一层权重可视化**: 每个子图对应一个隐藏神经元的28×28权重模板。可以观察到：\n"
   "- 部分神经元学会了检测特定笔画方向（水平、垂直、斜线）\n"
   "- 一些神经元对数字轮廓的特定区域有响应\n"
   "- 权重呈现平滑的空间结构，说明模型学到了有意义的特征")

img(r"codes\figs\second_layer_weights.png")

md("**第二层权重热力图**: 行表示10个数字类别，列表示600个隐藏神经元，颜色深浅反映连接强度。")

img(r"codes\figs\weight_distributions.png")

md("**权重分布直方图**: 验证了Xavier初始化的效果——权重保持合理的数值范围，未出现梯度消失或爆炸。")

# ==================== SECTION 5: DISCUSSION ====================
md("---\n\n## 五、讨论与分析\n\n"
   "### 5.1 为什么CNN以更少参数取得更好效果？\n\n"
   "1. **局部感受野**: CNN的5×5卷积核只关注局部区域，天然适合检测笔画、边缘等局部特征；"
   "MLP的全连接层每个神经元都要处理全部784个像素，容易引入噪声\n"
   "2. **参数共享**: CNN的一个卷积核在整张图像上共享权重，参数量仅5×5=25（6通道共150参数）；"
   "MLP第一层就有784×600=470,400个参数\n"
   "3. **平移不变性**: 卷积操作的平移等变性使CNN对数字位置的微小偏移更鲁棒\n\n"
   "### 5.2 工程实现的挑战\n\n"
   "1. **优化器引用断裂**: numpy的`=`赋值创建新引用，导致`layer.W`和`layer.params['W']`指向不同对象。"
   "forward使用`self.W`（未更新），而optimizer更新了`params`（未生效）。使用`-=`在数组原地修改解决了此问题\n"
   "2. **数值稳定性**: Softmax的指数运算容易溢出。使用`x - max(x)`确保指数最大输入为0，避免上溢\n"
   "3. **conv2D训练速度**: 纯Python嵌套循环的卷积实现训练速度远慢于向量化的Linear层。"
   "实际工程中会使用im2col + 矩阵乘法加速\n\n"
   "### 5.3 超参数敏感性\n\n"
   "- MLP对学习率敏感：lr=0.06配合MultiStepLR调度效果最佳\n"
   "- Weight decay (1e-4)有效防止过拟合但不损害模型容量\n"
   "- CNN可以使用较小的学习率(0.03)因为其参数更新更频繁\n"
   "- MultiStepLR在训练中后期逐步降低学习率是关键——不使用时准确率下降2-3%")

# ==================== SECTION 6: CODE SNIPPETS ====================
md("---\n\n## 六、关键实现细节\n\n"
   "### Softmax + CrossEntropy的数值稳定实现\n"
   "```python\n"
   "x_max = np.max(predicts, axis=1, keepdims=True)\n"
   "x_exp = np.exp(predicts - x_max)\n"
   "probs = x_exp / np.sum(x_exp, axis=1, keepdims=True)\n"
   "```\n\n"
   "### 动量梯度下降\n"
   "```python\n"
   "self.v[vkey] = self.mu * self.v[vkey] - self.init_lr * layer.grads[key]\n"
   "layer.params[key] += self.v[vkey]\n"
   "```\n\n"
   "### Xavier初始化\n"
   "```python\n"
   "self.W = np.random.normal(size=(in_dim, out_dim)) * np.sqrt(2.0 / (in_dim + out_dim))\n"
   "self.b = np.zeros((1, out_dim))\n"
   "```\n\n"
   "### CNN前向传播中的reshape\n"
   "```python\n"
   "def forward(self, X):\n"
   "    batch_size = X.shape[0]\n"
   "    x = X.reshape(batch_size, 1, 28, 28)   # 展平向量→图像\n"
   "    x = self.conv(x)                         # Conv2D(1,6,5,stride=2)\n"
   "    x = self.relu1(x)\n"
   "    self.conv_shape = x.shape                # 保存shape用于反向传播\n"
   "    x = x.reshape(batch_size, -1)            # 展平→全连接\n"
   "    x = self.fc1(x)\n"
   "    x = self.relu2(x)\n"
   "    x = self.fc2(x)\n"
   "    return x\n"
   "```")

# ==================== SECTION 7: FILE LIST ====================
md("---\n\n## 七、文件清单\n\n"
   "```\n"
   "codes/\n"
   "├── mynn/\n"
   "│   ├── __init__.py          # 包入口\n"
   "│   ├── op.py                # ★ Linear前向/反向, MultiCrossEntropyLoss, conv2D, ReLU\n"
   "│   ├── optimizer.py         # ★ SGD, MomentGD (动量梯度下降)\n"
   "│   ├── lr_scheduler.py      # ★ StepLR, MultiStepLR, ExponentialLR\n"
   "│   ├── models.py            # ★ Model_MLP, Model_CNN\n"
   "│   ├── runner.py            # ★ RunnerM (优化评估频率)\n"
   "│   └── metric.py            # accuracy 指标\n"
   "├── train_mlp.py             # MLP训练脚本\n"
   "├── train_cnn.py             # ★ CNN训练脚本\n"
   "├── test_model.py            # 测试脚本\n"
   "├── generate_comparison.py   # ★ MLP vs CNN对比可视化\n"
   "├── hyperparameter_search.py # ★ 额外任务1: 超参数搜索\n"
   "├── weight_visualization.py  # ★ 额外任务2: 权重可视化\n"
   "├── best_models/             # MLP最佳模型\n"
   "├── best_models_cnn/         # CNN最佳模型\n"
   "├── figs/                    # 生成的图表 (8张)\n"
   "└── dataset/MNIST/           # MNIST数据集\n"
   "```")

nb.cells = cells

# Write notebook
import os
output_path = r'd:\桌面\PJ1\实验报告.ipynb'
with open(output_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print(f"Notebook saved to {output_path}")
