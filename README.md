# ResNet50（PyTorch）+ 岩石标本识别系统

## 项目概述

本项目是一个基于ResNet50深度学习模型的岩石标本识别系统，使用PyTorch框架实现。该系统通过迁移学习技术，利用ImageNet预训练的ResNet50模型对不同类型的岩石进行分类识别。

### 项目特点

- **高性能**：基于ResNet50深度学习模型，具有出色的图像分类能力
- **迁移学习**：利用预训练模型加速训练过程，提高识别准确率
- **完整流程**：从数据准备、模型训练到预测和Web部署的完整解决方案
- **易于扩展**：支持添加新的岩石类别和数据集
- **多平台部署**：支持本地预测和Web服务部署

## 核心功能

1. **ResNet50网络结构实现**：完整实现了ResNet50的网络结构，包括Bottleneck残差块和前向推理
2. **数据集管理**：支持按类别组织的图片数据集，自动处理不同格式的图片
3. **模型训练**：支持迁移学习，可冻结或解冻骨干网络进行微调
4. **模型预测**：支持单张图片预测，返回Top-K预测结果
5. **Web服务**：提供基于FastAPI的Web接口，支持图片上传和在线预测

## 项目结构

```
resnet50/
├── resnet50_pytorch.py    # ResNet50网络结构实现
├── train_rocks.py         # 训练脚本
├── predict_rocks.py       # 预测脚本
├── serve_api.py           # Web API服务
├── data_rocks/            # 岩石数据集
│   ├── 岩石1花岗岩/        # 花岗岩图片
│   ├── 岩石2玄武岩/        # 玄武岩图片
│   └── 岩石3流纹岩/        # 流纹岩图片
├── checkpoints/           # 模型保存目录
│   └── best.pt            # 最佳模型
└── README.md              # 项目说明
```

## 环境要求

- Python 3.7+
- PyTorch 1.8+
- torchvision
- FastAPI
- uvicorn
- Pillow
- argparse
- pathlib

## 安装步骤

1. **克隆项目**

```bash
git clone <项目地址>
cd resnet50
```

2. **创建虚拟环境（可选）**

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate  # Windows
```

3. **安装依赖**

```bash
pip install -r requirements.txt
```

> 注：如果没有requirements.txt文件，可以手动安装所需依赖：
> ```bash
> pip install torch torchvision fastapi uvicorn Pillow
> ```

## 使用指南

### 1. 数据准备

将岩石图片按类别组织到`data_rocks`目录下，每个类别一个子文件夹：

```
data_rocks/
  岩石1花岗岩/
    image1.jpg
    image2.jpg
    ...
  岩石2玄武岩/
    image1.jpg
    image2.jpg
    ...
  岩石3流纹岩/
    image1.jpg
    image2.jpg
    ...
```

**图片要求**：
- 支持格式：`*.jpg / *.jpeg / *.png / *.bmp / *.webp`
- 尺寸：无需手动调整，训练时会自动处理
- 颜色通道：支持RGB、灰度图和带透明通道的图片
- 数量：每类建议至少30张，推荐100+张以获得更好的效果

### 2. 模型训练

使用`train_rocks.py`脚本进行模型训练：

```bash
python -u train_rocks.py --data-dir data_rocks --epochs 10 --batch-size 16 --device auto
```

**训练参数说明**：
- `--data-dir`：数据集目录路径
- `--epochs`：训练轮数
- `--batch-size`：批量大小
- `--device`：设备选择（auto/cpu/cuda）
- `--unfreeze-backbone`：是否解冻骨干网络（全量微调）
- `--out`：模型保存路径

训练完成后，最佳模型会保存到`checkpoints/best.pt`。

### 3. 单张图片预测

使用`predict_rocks.py`脚本对单张岩石图片进行预测：

```bash
python -u predict_rocks.py --ckpt checkpoints/best.pt --image path/to/your_rock.jpg --topk 3
```

**预测参数说明**：
- `--ckpt`：模型 checkpoint 路径
- `--image`：待预测图片路径
- `--topk`：返回Top-K预测结果
- `--device`：设备选择（auto/cpu/cuda）

### 4. Web服务部署

使用`serve_api.py`脚本启动Web服务：

```bash
python -u serve_api.py --ckpt checkpoints/best.pt --host 127.0.0.1 --port 8000 --device auto
```

**服务参数说明**：
- `--ckpt`：模型 checkpoint 路径
- `--host`：服务主机地址
- `--port`：服务端口
- `--device`：设备选择（auto/cpu/cuda）

启动后，在浏览器中打开 `http://127.0.0.1:8000/`，上传岩石图片即可获得识别结果。

## 配置说明

### 训练配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| data_dir | str | 必填 | 数据集目录路径 |
| out | str | checkpoints/best.pt | 模型保存路径 |
| epochs | int | 10 | 训练轮数 |
| batch_size | int | 16 | 批量大小 |
| lr | float | 3e-4 | 学习率 |
| weight_decay | float | 1e-4 | 权重衰减 |
| val_split | float | 0.2 | 验证集占比 |
| num_workers | int | 0 | 数据加载线程数 |
| seed | int | 42 | 随机种子 |
| device | str | auto | 设备选择 |
| freeze_backbone | bool | True | 是否冻结骨干网络 |

### 预测配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| ckpt | str | 必填 | 模型 checkpoint 路径 |
| image | str | 必填 | 待预测图片路径 |
| topk | int | 3 | 返回Top-K预测结果 |
| device | str | auto | 设备选择 |

### Web服务配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| ckpt | str | 必填 | 模型 checkpoint 路径 |
| host | str | 127.0.0.1 | 服务主机地址 |
| port | int | 8000 | 服务端口 |
| device | str | auto | 设备选择 |

## 性能评估

### 模型性能

- **参数量**：ResNet50模型约25.6M参数
- **推理速度**：在CPU上约0.1-0.3秒/张，在GPU上约0.01-0.05秒/张
- **准确率**：取决于数据集质量和数量，一般在85%-95%之间

### 内存要求

- **训练**：建议至少8GB内存，使用GPU可显著提高性能
- **推理**：约2GB内存即可运行

## 常见问题解答

### Q: 训练时出现内存不足错误怎么办？
A: 可以尝试减小批量大小（`--batch-size`），或使用`--device cpu`在CPU上训练。

### Q: 预测结果不准确怎么办？
A: 可能的原因包括：
- 数据集数量不足：增加每类图片数量
- 数据集质量差：确保图片清晰，光照一致
- 训练轮数不够：增加`--epochs`参数
- 未解冻骨干网络：尝试使用`--unfreeze-backbone`参数

### Q: 如何添加新的岩石类别？
A: 在`data_rocks`目录下创建新的子文件夹，放入对应类别的图片，然后重新训练模型。

### Q: 如何提高模型性能？
A: 可以尝试：
- 增加训练数据量和多样性
- 使用数据增强技术
- 调整学习率和优化器参数
- 尝试不同的骨干网络（如ResNet101、ConvNeXt等）

### Q: 如何部署到生产环境？
A: 可以：
- 使用Docker容器化部署
- 部署到云服务器
- 导出为ONNX格式，部署到其他平台

## 贡献指南

欢迎对本项目进行贡献！以下是贡献的步骤：

1. **Fork** 本仓库
2. **Clone** 你的Fork到本地
3. 创建新的分支：`git checkout -b feature/your-feature`
4. 实现你的功能或修复
5. 提交你的更改：`git commit -m 'Add some feature'`
6. 推送到你的Fork：`git push origin feature/your-feature`
7. 创建一个**Pull Request**

### 贡献内容

- 改进模型性能
- 添加新的功能
- 修复bug
- 完善文档
- 提供更多的岩石数据集

## 许可证

本项目采用MIT许可证，详见LICENSE文件。

## 联系方式

如有问题或建议，请通过以下方式联系：

- 邮箱：your-email@example.com
- GitHub：https://github.com/your-username/resnet50-rock-classification

---

**注**：本项目仅供学习和研究使用，如有商业用途请联系作者。