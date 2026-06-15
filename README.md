# PointerMeter-Recognition

> 指针式仪表读数识别 — 基于图像处理的Python实现

## 项目简介

本仓库包含指针式仪表（如压力表、温度计等）的读数识别代码，通过图像处理技术实现仪表读数的自动提取。

主要功能：
- 图像预处理（去雾、去雨、超分辨率重建）
- 表盘区域提取（显著性分割、透视校正）
- 指针识别与定位（Freeman链码、椭圆拟合）
- 仪表读数计算

---

## 代码结构

```
PointerMeter-Recognition/
├── README.md
├── requirements.txt
└── src/
    ├── preprocessing/       ← 图像预处理
    │   ├── dehaze.py
    │   ├── derain.py
    │   └── super_resolution.py
    ├── correction/          ← 表盘校正
    │   ├── isnet.py
    │   ├── perspective.py
    │   └── affine.py
    ├── pointer/            ← 指针提取
    │   ├── chain_code.py
    │   ├── ellipse_fit.py
    │   └── angle_calc.py
    └── recognition/         ← 读数识别
        ├── segmentation.py
        └── reading_calc.py
```

---

## 模块说明

### 1. 图像预处理（preprocessing/）

**功能**：去除图像中的雨雾干扰，提升图像质量。

| 文件 | 功能 |
|------|------|
| `dehaze.py` | 暗通道先验去雾 |
| `derain.py` | PReNet去雨 |
| `super_resolution.py` | SRResNet超分辨率重建 |

```python
# 使用示例
from preprocessing import dehaze, derain, super_resolution

# 去雾
dehaze.process(input="hazy.jpg", output="dehazed.jpg")

# 去雨
derain.process(input="rainy.jpg", output="derained.jpg")

# 超分辨率
sr_image = super_resolution.process(input="low_res.jpg", scale=4)
```

---

### 2. 表盘校正（correction/）

**功能**：从复杂背景中提取表盘区域，并对倾斜图像进行校正。

| 文件 | 功能 |
|------|------|
| `isnet.py` | IS-Net显著性分割 |
| `perspective.py` | 透视变换校正 |
| `affine.py` | 仿射变换二次校正 |

```python
# 使用示例
from correction import isnet, perspective

# 分割表盘区域
mask = isnet.segment(input="meter.jpg")

# 透视校正
corrected = perspective.correct(image="meter.jpg", mask=mask, output="corrected.jpg")
```

---

### 3. 指针提取（pointer/）

**功能**：从校正后的表盘图像中提取指针轮廓，并计算指针角度。

| 文件 | 功能 |
|------|------|
| `chain_code.py` | Freeman链码计算 |
| `ellipse_fit.py` | 椭圆拟合指针 |
| `angle_calc.py` | 指针角度计算 |

```python
# 使用示例
from pointer import chain_code, angle_calc

# 读取校正后的图像
image = cv2.imread("corrected.jpg")

# 提取指针轮廓（需自行实现轮廓检测）
contour = ... 

# 计算Freeman链码
code = chain_code.compute(contour)

# 计算指针角度
angle = angle_calc.compute(contour)
print(f"指针角度: {angle} 度")
```

---

### 4. 读数识别（recognition/）

**功能**：根据指针角度计算仪表读数。

| 文件 | 功能 |
|------|------|
| `segmentation.py` | 仪表分割（可选，用于复杂背景） |
| `reading_calc.py` | 读数计算 |

```python
# 使用示例
from recognition import reading_calc

reading = reading_calc.compute(
    pointer_angle=45.0,      # 指针角度（度）
    zero_angle=0.0,           # 零刻度角度
    full_angle=270.0,         # 满刻度角度
    min_value=0.0,            # 最小值
    max_value=100.0            # 最大值
)

print(f"仪表读数: {reading}")
```

---

## 安装依赖

```bash
pip install -r requirements.txt
```

**requirements.txt**：

```
opencv-python>=4.5.0
numpy>=1.21.0
torch>=1.8.0
torchvision>=0.9.0
Pillow>=8.0.0
```

---

## 完整使用示例

```python
# main.py

# 1. 图像预处理
from preprocessing import dehaze, derain, super_resolution

image = "meter.jpg"
image = dehaze.process(image)          # 去雾（若需要）
image = derain.process(image)          # 去雨（若需要）
image = super_resolution.process(image) # 超分辨率

# 2. 表盘校正
from correction import isnet, perspective

mask = isnet.segment(image)
corrected = perspective.correct(image, mask)

# 3. 指针提取
from pointer import angle_calc

# 轮廓检测（需自行实现）
gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
pointer_contour = max(contours, key=cv2.contourArea)  # 假设最长轮廓是指针

# 计算指针角度
angle = angle_calc.compute(pointer_contour)

# 4. 读数计算
from recognition import reading_calc

reading = reading_calc.compute(
    pointer_angle=angle,
    zero_angle=0.0,
    full_angle=270.0,
    min_value=0.0,
    max_value=100.0
)

print(f"仪表读数: {reading}")
```

---

## 文件说明

| 目录 | 文件数 | 说明 |
|-------|--------|------|
| `src/preprocessing/` | 3 | 图像预处理相关代码 |
| `src/correction/` | 3 | 表盘校正相关代码 |
| `src/pointer/` | 3 | 指针提取相关代码 |
| `src/recognition/` | 2 | 读数识别相关代码 |
| **总计** | **11** | 不含预训练模型和数据 |

---

## 已知问题

1. **预训练模型未包含**：IS-Net、PReNet、SRResNet的预训练模型文件较大，需自行下载。
2. **参数需调整**：代码中的阈值、迭代次数等参数是针对特定数据集调整的，换数据需重新调参。
3. **部分代码不完整**：某些函数可能只提供了接口，具体实现需参考原论文或自行编写。
4. **环境依赖**：代码在Python 3.8 + PyTorch 1.8环境下编写，更高版本可能需要修改。

---

## 参考文献

1. He K, et al. "Single Image Haze Removal Using Dark Channel Prior." CVPR 2009.
2. Ren D, et al. "Progressive Image Deraining Networks." CVPR 2019.
3. Ledig C, et al. "Photo-Realistic Single Image Super-Resolution Using a GAN." CVPR 2017.
4. Qin X, et al. "U2-Net: Going Deeper with Nested U-Structure." Pattern Recognition 2020.
5. Freeman H. "Computer Processing of Line Drawing Images." ACM Computing Surveys 1974.

---

## License

MIT License —— 代码按原样提供，无任何担保。

---

**最后更新**：2024年6月
