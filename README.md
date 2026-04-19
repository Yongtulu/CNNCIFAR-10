# CIFAR-10 CNN 图像分类 —— 从零实现

基于 PyTorch 从零搭建卷积神经网络（CNN），在 CIFAR-10 数据集上完成十分类任务，最终测试准确率约 **88–91%**。本项目以**学习为导向**，Notebook 中每个阶段均附有详细中文注释与原理讲解。

---

## 数据集

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 包含 60,000 张 32×32 RGB 彩色图片，共 10 个类别：

| 编号 | 类别（中） | 类别（英） |
|:---:|:---:|:---:|
| 0 | 飞机 | airplane |
| 1 | 汽车 | automobile |
| 2 | 鸟 | bird |
| 3 | 猫 | cat |
| 4 | 鹿 | deer |
| 5 | 狗 | dog |
| 6 | 青蛙 | frog |
| 7 | 马 | horse |
| 8 | 船 | ship |
| 9 | 卡车 | truck |

训练集 50,000 张，测试集 10,000 张，数据集首次运行时自动下载。

---

## 网络架构

VGG 风格的 4 块卷积网络，参数量约 **7M**：

```
输入 [B, 3, 32, 32]
  ↓
Block 1: Conv(3→64)×2   + BN + ReLU → MaxPool  →  [B, 64,  16, 16]
Block 2: Conv(64→128)×2 + BN + ReLU → MaxPool  →  [B, 128,  8,  8]
Block 3: Conv(128→256)×2+ BN + ReLU → MaxPool  →  [B, 256,  4,  4]
Block 4: Conv(256→512)×2+ BN + ReLU → GlobalAvgPool → [B, 512, 1, 1]
  ↓
Linear(512→256) → BN → ReLU → Dropout(0.5) → Linear(256→10)
  ↓
输出 [B, 10]
```

---

## 训练配置

| 超参数 | 值 |
|:---|:---|
| Batch Size | 128 |
| Epochs | 30 |
| 优化器 | SGD + Nesterov Momentum (0.9) |
| 初始学习率 | 0.1 |
| 学习率调度 | 余弦退火（CosineAnnealingLR） |
| Weight Decay | 5e-4 |
| 数据增强 | RandomCrop + RandomHorizontalFlip + ColorJitter |
| 正则化 | Dropout + Weight Decay + Label Smoothing (0.1) |
| 权重初始化 | Kaiming Normal（卷积层）/ Xavier（全连接层） |

---

## 项目结构

```
CNNCIFAR-10/
├── CIFAR10_CNN.ipynb          # 主 Notebook（含全部代码与中文讲解）
├── best_model.pth             # 最佳模型权重
├── cifar10_cnn_checkpoint.pth # 完整训练检查点
├── sample_images.png          # 数据集样本展示
├── lr_schedule.png            # 学习率调度曲线
├── training_curves.png        # 训练/测试损失与准确率曲线
├── confusion_matrix.png       # 混淆矩阵
├── per_class_accuracy.png     # 各类别准确率
├── predictions.png            # 预测结果可视化
└── data/                      # CIFAR-10 数据集（自动下载）
```

---

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/<your-username>/CNNCIFAR-10.git
cd CNNCIFAR-10
```

### 2. 安装依赖

```bash
pip install torch torchvision scikit-learn seaborn matplotlib
```

> **GPU 加速**：安装对应 CUDA 版本的 PyTorch 可大幅加速训练；Apple M 系列芯片会自动使用 MPS 加速。

### 3. 运行 Notebook

```bash
jupyter notebook CIFAR10_CNN.ipynb
```

按顺序执行各 Cell 即可完成完整训练与评估。

---

## Notebook 内容导航

| 阶段 | 内容 |
|:---:|:---|
| 第一阶段 | 环境准备、库导入、设备检测 |
| 第二阶段 | 数据加载、归一化、数据增强 |
| 第三阶段 | 数据集可视化 |
| 第四阶段 | CNN 模型定义与权重初始化 |
| 第五阶段 | 损失函数、优化器、学习率调度 |
| 第六阶段 | 训练与验证循环 |
| 第七阶段 | 训练曲线可视化 |
| 第八阶段 | 混淆矩阵与分类报告 |
| 第九阶段 | 预测结果可视化 |
| 第十阶段 | 模型保存与单图推理 |

---

## 可视化结果

<table>
  <tr>
    <td align="center"><img src="sample_images.png" width="420"/><br/>数据集样本</td>
    <td align="center"><img src="training_curves.png" width="420"/><br/>训练曲线</td>
  </tr>
  <tr>
    <td align="center"><img src="confusion_matrix.png" width="420"/><br/>混淆矩阵</td>
    <td align="center"><img src="per_class_accuracy.png" width="420"/><br/>各类别准确率</td>
  </tr>
</table>

---

## 进一步改进方向

- 使用 **ResNet / DenseNet** 等现代架构提升准确率
- 引入 **Mixup / CutMix** 等更强数据增强策略
- 使用 **ImageNet 预训练权重**进行迁移学习
- 添加 **Warmup** 学习率策略

---

## 参考

- [CIFAR-10 官网](https://www.cs.toronto.edu/~kriz/cifar.html)
- [PyTorch 官方文档](https://pytorch.org/docs/)
- Karen Simonyan & Andrew Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition* (VGGNet, 2014)
