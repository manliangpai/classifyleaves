# ClassifyLeaves（树叶图像分类）

基于 PyTorch 的多类别树叶图像分类项目：使用 **CSV 标注** 与 **K 折交叉验证** 训练，**ResNet18** 迁移学习，并支持在 `train.csv` 子集上自检预测、对 `test.csv` 生成提交文件。

## 功能概览

- **数据**：`train.csv`（`image, label`）、`test.csv`（`image`）、图片位于 `data/images/`；支持默认图像增强与 ImageNet 归一化（输入建议为 224×224 RGB）。
- **训练**：分层 K 折（`StratifiedKFold`）、每折保存验证集最优权重 `outputs/checkpoints/fold{k}_best.pth`。
- **配置**：`configs/classify_leaves.yaml` 管理超参；命令行参数可覆盖 YAML。
- **日志**：每次训练在 `outputs/logs/run_<时间戳>/` 下保存本次使用的 YAML 副本与 **`metrics.tsv`**（制表符分隔，便于查看）。
- **推理**：`infer.py` 在训练集子集上对比预测与真实标签；`submission.py` 对测试集生成 `submission.csv`（默认多折 logits 集成，或单权重）。

## Kaggle 成绩（参考）

本仓库的训练与提交流程对应 Kaggle 赛题 **[Classify Leaves](https://www.kaggle.com/competitions/classify-leaves)**（树叶物种分类，组织者含 Mu Li 等）。

| 提交文件 | 状态 | Public Score | Private Score |
|----------|------|----------------|---------------|
| `submission.csv` | Complete（截止后提交） | **0.96090** | **0.96363** |

说明：**截止后提交**不计入正式排行榜，分数仅供自测与复现对照；上表为个人在该赛题上的一次提交结果。

## 环境要求

- Python 3.10+（推荐）
- CUDA GPU（可选；无 GPU 时会回退到 CPU，速度较慢）

## 安装依赖

在项目根目录执行：

```bash
pip install -r requirements.txt
```

主要依赖：`torch`、`torchvision`、`pandas`、`scikit-learn`、`Pillow`、`PyYAML`。

## 数据目录约定

将数据放在仓库根下的 `data/` 中（该目录默认被 `.gitignore` 忽略，不进入版本库）：

```text
data/
├── train.csv          # 列：image, label（label 为类别名字符串）
├── test.csv           # 列：image（无标签，用于提交）
├── sample_submission.csv   # 提交格式样例
└── images/            # 图片，路径与 CSV 中 image 列一致，如 images/0.jpg
```

## 训练

默认读取 `configs/classify_leaves.yaml`。在项目根目录执行：

```bash
# 仅检查数据与模型前向（不训练）
python src/train.py

# 正式训练（按 YAML：如单折或 run_all_folds 等）
python src/train.py --do_train
```

常用命令行覆盖示例：

```bash
python src/train.py --do_train --config configs/classify_leaves.yaml --fold_index 0 --epochs 5
python src/train.py --do_train --batch_size 64 --lr 3e-4
python src/train.py --do_train --no-pretrained          # 不加载 ImageNet 权重（离线/从零）
python src/train.py --do_train --pretrained             # 显式使用预训练（若 YAML 为 false 可覆盖）
```

输出说明：

- **权重**：`outputs/checkpoints/fold0_best.pth` …（与折数一致）
- **本次运行日志**：`outputs/logs/run_YYYYMMDD_HHMMSS/`
  - `classify_leaves.yaml`（或你指定的配置文件名的副本）
  - `metrics.tsv`（每个 epoch 一行：`train/val` 的 loss、acc、`lr`、`best_val_acc_so_far` 等）

后台训练示例：

```bash
nohup python src/train.py --do_train > outputs/train_console.log 2>&1 &
```

## 在训练集上快速检查预测（infer）

需已有与训练时一致的 checkpoint（含 `model_state` 与 `class_to_idx`）：

```bash
python src/infer.py --ckpt outputs/checkpoints/fold0_best.pth --num_samples 20
python src/infer.py --ckpt outputs/checkpoints/fold0_best.pth --indices 0,1,2,10
```

## 生成测试集提交文件（submission）

- **默认**：自动加载 `outputs/checkpoints/` 下 `fold0_best.pth` … `fold{n_splits-1}_best.pth`，对 logits **求和** 后取 `argmax`（与平均 logits 的 argmax 等价），写出与 `sample_submission.csv` 相同列格式的 **`image,label`**。

```bash
python src/submission.py
```

- **仅使用某一折权重**：

```bash
python src/submission.py --ckpt outputs/checkpoints/fold0_best.pth
```

- **自定义输出路径**（默认 `output/submission.csv`）：

```bash
python src/submission.py --out output/submission.csv
```

## 项目结构（核心）

```text
classifyleaves/
├── configs/
│   └── classify_leaves.yaml   # 训练超参
├── data/                      # 数据（本地放置，默认不入库）
├── src/
│   ├── datasets/
│   │   └── leaves_dataset.py
│   ├── models/
│   │   └── resnet_transfer.py
│   ├── engine/
│   │   └── trainer.py
│   ├── train.py
│   ├── infer.py
│   └── submission.py
├── outputs/                   # 训练产生（默认不入库）：checkpoints、logs
├── output/                    # 默认可放置 submission.csv
├── requirements.txt
└── README.md
```

## 模型说明

当前训练脚本仅支持 **`model: resnet18`**（见 `src/models/resnet_transfer.py`）：加载 torchvision ResNet18，替换最后一层全连接为 `num_classes` 维。更换骨干需在代码中扩展 `build_model` 与对应权重加载逻辑。

## 常见问题

1. **必须用 `python` 运行脚本**  
   应执行 `python src/train.py`，不要直接 `./src/train.py`（除非已加 shebang 与可执行权限）。

2. **单卡上与其他任务共用 GPU**  
   可适当减小 `batch_size`；若显存不足会 OOM，需再降 batch 或错峰训练。

3. **完全离线且从未下载过预训练权重**  
   使用 `--no-pretrained`，避免首次拉取 ImageNet 权重。

4. **读取 `metrics.tsv`**  

   ```python
   import pandas as pd
   df = pd.read_csv("outputs/logs/run_xxx/metrics.tsv", sep="\t")
   ```

## 许可证与致谢

学习用项目；数据与赛题规则以你实际使用的数据集说明为准。预训练权重来自 torchvision / PyTorch 官方生态。
