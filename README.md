# LumeSerein

输入一张图片和一段配文，输出正面、中性或负面，以及三个类别的分数。第一阶段使用 MVSA-Single 图文一致样本。文本分支是字符 TF-IDF 加逻辑回归，图像分支是冻结的 ImageNet ResNet-18 加三分类线性头。两个分支的类别概率按验证集确定的权重融合。 [MVSA-Single 数据集](https://mcrlab.net/research/mvsa-sentiment-analysis-on-multi-view-social-data/) · [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

## 在 PyCharm 中训练和使用

打开 [notebooks/phase1.ipynb](notebooks/phase1.ipynb)，在右上角选择项目 `.venv` 对应的 Python kernel。首次训练按以下顺序运行。

1. **工作区与配置**。确认 kernel 和项目路径。现有数据放在 `data/raw/MVSA_Single/`，其中应有 `labelResultAll.txt` 和保存同 ID 图片、文本的 `data/`。
2. **准备配对数据**。生成 `data/manifests/mvsa_single_v1/`。查看各划分是否覆盖三类。在重复实验中复用清单，保持评估样本一致。
3. **训练并保存模型**。默认用三个种子各训练 5 轮图像线性头，共用固定图像特征和文本模型。结果写到 `runs/phase1/`。首次使用 ResNet-18 时，Torchvision 会从已有本地缓存加载 ImageNet 权重，缓存缺少时自动下载。
4. **评估测试集**。查看 `reports/phase1/comparison.csv` 的宏平均 F1 和各类召回率。打开 `errors.csv`，抽查最多 10 条高置信错例并填写复核类别。完整混淆矩阵和三种子的均值、标准差在 `metrics.json`。
5. **预测自己的图文**。运行第 5 节，换成自己的图片路径和配文。已有 `runs/phase1/` 时，新开 kernel 只需运行第 1、5 节。连续预测多张图片时可以复用同一个 `predictor`。

模型输出的中文类别是界面标签。MVSA-Single 取自 Twitter，用中文配文时需要在带中文标注的样本上单独检验效果。图文情绪冲突时仍会给出三类之一，冲突样本的联合分类表现需要另行标注评估。 [MVSA-Single 数据说明](https://mcrlab.net/research/mvsa-sentiment-analysis-on-multi-view-social-data/)

## 命令行入口

如需从项目根目录用 PowerShell 操作，现有 `.venv` 可先安装可编辑包。新环境按 `pyproject.toml` 安装依赖，使用 GPU 时按设备选择对应的 PyTorch 发行版。 [PyTorch 2.11 安装方式](https://pytorch.org/get-started/previous-versions/#v2110)

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
.\.venv\Scripts\python.exe -m lumeserein prepare
.\.venv\Scripts\python.exe -m lumeserein train
.\.venv\Scripts\python.exe -m lumeserein evaluate
.\.venv\Scripts\python.exe -m lumeserein predict --image "D:\Photos\my_photo.jpg" --text "I love how quiet the city feels after the rain."
```

`predict` 默认加载 `runs/phase1/` 中验证宏平均 F1 最高的融合模型。部署时保留整个运行目录，并准备同版本的依赖和 ResNet-18 预训练权重。文本模型使用 Joblib，请加载自己生成的运行目录。

重复训练时可用 `train --output runs/phase1_v2`。评估和预测用 `--run runs/phase1_v2`，评估同时通过 `--output reports/phase1_v2` 指定报告目录。配置中的相对路径从项目根目录解析。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| `pyproject.toml` | 包元数据、依赖与命令行入口 |
| `configs/phase1.toml` | 数据路径、设备、实验种子与超参数 |
| `src/lumeserein/data/` | 数据解析、去重、分组划分、清单校验 |
| `src/lumeserein/models/` | 图像编码、文本分类、线性头和概率融合 |
| `src/lumeserein/` | 训练、评估、预测和命令行编排 |
| `notebooks/phase1.ipynb` | PyCharm 操作入口 |
| `data/raw/`、`data/manifests/`、`data/processed/` | 本地数据、版本化清单、图像特征缓存 |
| `runs/`、`reports/` | 训练产物与测试报告 |

## 数据和评估约定

- 清单固定类别顺序 `negative`、`neutral`、`positive`。原始表头是 `ID<TAB>text,image`。配文优先按 UTF‑8 解码，其次尝试 GB18030。只给图文标签相同的样本生成监督标签。图文标签不一致的配对写到 `challenge.csv`，并记录其组是否与某个监督划分相关。
- 感知哈希结合相同 RGB 像素和相同配文分组，再按约 70%／15%／15% 划分。相同图文配对的重复记录只保留一条，标签冲突的重复记录排除。近重复分组是启发式，清单内保留组号用于人工复查。
- `data_report.json` 保存原始与可用配对的图文标签交叉表、筛除原因、各类计数和清单校验值。配置中的 `rights_id` 是本地来源或授权记录引用。原始数据、含配文的清单和错例报告均保存在本地。
- 对照项包括多数类、仅文本、仅图像、等权融合、验证集加权融合、打乱测试图像后的加权融合。用训练集拟合模型，用验证集选择图像头和融合权重，留出测试集用于最终评估。
