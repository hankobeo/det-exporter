# DETR Exporter

DETR系列模型（D-FINE、DEIM）的ONNX导出和推理工具库。

## 目录结构

```
det-exporter/
├── models/              # 模型子模块
│   ├── dfine/          # D-FINE模型
│   ├── deim/           # DEIM模型
│   └── rfdetr/         # RF-DETR（预留）
├── export/             # ONNX导出脚本
│   ├── export_dfine_no_postprocess.py
│   ├── export_dfine_with_postprocess.py
│   └── export_deim_no_postprocess.py
├── infer/              # ONNX推理脚本
│   ├── onnx_dfine_inf_no_postprocess.py
│   ├── onnx_dfine_inf_with_postprocess.py
│   └── onnx_deim_inf_no_postprocess.py
├── images/             # 测试图片（自行创建）
├── .gitmodules         # 子模块配置
├── .gitignore          # Git忽略文件
└── README.md           # 本文件
```

## 快速开始

### 克隆项目

```bash
git clone <your-repo-url>
cd det-exporter
git submodule update --init --recursive
```

## ONNX导出

### D-FINE模型导出

**不带后处理（推荐用于自定义后处理）：**
```bash
python export/export_dfine_no_postprocess.py \
    -c models/dfine/configs/dfine/dfine_hgnetv2_s_coco.yml \
    -r dfine_s_coco.pth \
    --height 640 \
    --width 640
```

**带后处理（直接输出检测结果）：**
```bash
python export/export_dfine_with_postprocess.py \
    -c models/dfine/configs/dfine/dfine_hgnetv2_s_coco.yml \
    -r dfine_s_coco.pth \
    --height 640 \
    --width 640
```

### DEIM模型导出

```bash
python export/export_deim_no_postprocess.py \
    -c models/deim/configs/deim_dfine/deim_hgnetv2_s_coco.yml \
    -r deim_dfine_hgnetv2_s_coco_120e.pth
```

### 自定义数据集模型导出

如果使用自己训练的模型，需要先修改数据集配置中的 `num_classes`：

```bash
# 编辑 models/dfine/configs/dataset/coco_detection.yml
# 修改 num_classes 为你的类别数
```

## ONNX推理

### D-FINE模型推理

**不带后处理的模型：**
```bash
python infer/onnx_dfine_inf_no_postprocess.py \
    --onnx dfine_s_coco_no_postprocess_640x640.onnx \
    --input images/bus.jpg \
    --num_classes 80 \
    --threshold 0.4
```

**带后处理的模型：**
```bash
python infer/onnx_dfine_inf_with_postprocess.py \
    --onnx dfine_s_coco_with_postprocess_640x640.onnx \
    --input images/bus.jpg \
    --threshold 0.4
```

### DEIM模型推理

```bash
python infer/onnx_deim_inf_no_postprocess.py \
    --onnx deim_dfine_hgnetv2_s_coco_120e_no_postprocess_640x640.onnx \
    --input images/bus.jpg \
    --num_classes 80 \
    --threshold 0.4
```


## 模型下载

- D-FINE: [https://github.com/Peterande/D-FINE](https://github.com/Peterande/D-FINE)
- DEIM: [https://github.com/Intellindust-AI-Lab/DEIM](https://github.com/Intellindust-AI-Lab/DEIM)
