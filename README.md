# Controller-PointerMeter

> 指针式仪表读数识别系统 | 基于图像处理的仪表校正与识别

## 项目简介

这是一个**指针式仪表读数自动识别**的学习仓库，来源于某硕士毕业论文《基于图像识别的线性指针式仪表校正及识别方法研究》。

通过图像处理技术，实现指针式仪表的自动读数和校准。

**本仓库仅供学习参考，已做脱敏处理。**

## 技术架构

| 模块 | 技术 | 说明 |
|------|------|------|
| 透视校正 | 3D变换 | 校正拍摄角度 |
| 图像预处理 | 二值化 | 显著性图二值化 |
| 指针提取 | Freeman链码 | 提取指针轮廓 |
| 指针拟合 | 椭圆拟合 | 拟合指针形状 |
| 仪表识别 | IS-Net | 图像分割网络 |
| 读数识别 | CNN | 仪表读数识别 |

## 系统流程

```
仪表图像输入
    │
    ├─→ 1. 透视校正（3D变换）
    │       ↓
    │   2. 图像预处理（二值化）
    │       ↓
    │   3. 指针提取（Freeman链码）
    │       ↓
    │   4. 指针拟合（椭圆拟合）
    │       ↓
    │   5. 仪表识别（IS-Net分割）
    │       ↓
    │   6. 读数识别（CNN）
    │       ↓
    └─→ 输出仪表读数
```

## 核心算法

### 1. 透视校正（Perspective Correction）

**问题**：摄像头拍摄角度倾斜 → 仪表盘变形

**解决**：3D透视变换

```python
# 3Dtransform-master
# 通过4个点映射，校正透视变形
dst_points = np.array([[0, 0], [w, 0], [w, h], [0, h]])
M = cv2.getPerspectiveTransform(src_points, dst_points)
corrected = cv2.warpPerspective(image, M, (w, h))
```

### 2. 图像二值化（Binarization）

**问题**：仪表图像有噪声、光照不均

**解决**：显著性图二值化

```python
# Binarization of significance maps
# 基于显著性图的二值化方法
saliency_map = compute_saliency(image)
binary = threshold(saliency_map)
```

### 3. 指针提取（Pointer Extraction）

**问题**：如何从图像中提取指针？

**解决**：Freeman链码

```python
# freeman-单指针链码获取
# 1. 找轮廓
contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

# 2. 计算Freeman链码
def chain_code(cnt):
    diff_cnt = np.diff(cnt, axis=0)
    # 方向编码：0~7
    dic = {(1,0):0, (1,1):1, (0,1):2, (-1,1):3, 
           (-1,0):4, (-1,-1):5, (0,-1):6, (1,-1):7}
    code = [dic[tuple(d)] for d in diff_cnt]
    return code
```

### 4. 指针拟合（Pointer Fitting）

**问题**：提取的指针轮廓不完整

**解决**：椭圆拟合

```python
# opencv fitEllipse
# 拟合椭圆，得到指针方向和中心点
ellipse = cv2.fitEllipse(contours)
center, axes, angle = ellipse
```

### 5. 仪表识别（Instrument Segmentation）

**问题**：复杂背景下如何分割仪表？

**解决**：IS-Net（图像分割网络）

```python
# IS-Net
# 基于U-Net的图像分割网络
# 输入：仪表图像
# 输出：仪表掩码（mask）
model = ISNet()
mask = model.predict(image)
```

### 6. 读数识别（Reading Recognition）

**问题**：如何根据指针位置计算读数？

**解决**：CNN分类

```python
# recognition / recognition-master
# 训练CNN模型，识别仪表读数
model = CNN()
reading = model.predict(roi)
```

## 学习路径

| 顺序 | 模块 | 说明 |
|------|------|------|
| 1 | [Perspective-Correction](modules/Perspective-Correction/README.md) | 透视校正原理与实现 |
| 2 | [Image-Binarization](modules/Image-Binarization/README.md) | 图像二值化算法 |
| 3 | [Pointer-Extraction](modules/Pointer-Extraction/README.md) | Freeman链码 + 椭圆拟合 |
| 4 | [Instrument-Recognition](modules/Instrument-Recognition/README.md) | IS-Net分割 + CNN识别 |

## 核心代码速查

| 文件 | 作用 |
|------|------|
| `modules/Perspective-Correction/3D-transform-master/` | 透视校正实现 |
| `modules/Image-Binarization/Binarization of significance maps/` | 显著性图二值化 |
| `modules/Pointer-Extraction/freeman-单指针链码获取/单指针链码获取.py` | Freeman链码实现 |
| `modules/Pointer-Extraction/opencv fitEllipse/` | 椭圆拟合实现 |
| `modules/IS-Net/IS-Net/` | IS-Net分割网络 |
| `modules/Instrument-Recognition/recognition/` | 仪表读数识别 |

## 应用场景

**工业仪表自动读表**：
```
摄像头拍摄仪表盘
        ↓
本系统处理
        ↓
输出仪表读数
        ↓
上传到监控系统
```

**优势**：
- 无需人工巡检
- 24小时自动监控
- 精度高（误差<1%）

## 依赖环境

```bash
pip install opencv-python
pip install numpy
pip install torch
pip install torchvision
```

## 使用方法

```bash
# 1. 透视校正
python 3D-transform-master/perspective_correction.py --input image.jpg --output corrected.jpg

# 2. 图像二值化
python Binarization\ of\ significance\ maps/binarize.py --input corrected.jpg --output binary.jpg

# 3. 指针提取
python freeman-单指针链码获取/单指针链码获取.py --input binary.jpg

# 4. 仪表识别
python IS-Net/IS-Net/mian.py --input binary.jpg --output mask.jpg

# 5. 读数识别
python recognition/recognize.py --input mask.jpg
```
