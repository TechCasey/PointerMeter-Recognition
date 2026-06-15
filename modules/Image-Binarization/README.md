# Image-Binarization - 图像二值化

## 1. 问题背景

**为什么需要二值化？**

指针式仪表的图像通常有：
- 复杂的背景（管道、设备、墙壁）
- 光照不均（阴影、反光）
- 噪声（灰尘、划痕）

```
原始图像：             二值化后：
┌────────────┐         ┌────────────┐
│ 复杂背景   │         │  黑白分明   │
│ 灰度变化   │   →     │  指针突出   │
│ 噪声干扰   │         │  背景干净   │
└────────────┘         └────────────┘
```

## 2. 传统二值化方法

### 2.1 全局阈值

```python
import cv2
import numpy as np

# 读取图像
image = cv2.imread('meter.jpg', cv2.IMREAD_GRAYSCALE)

# 全局阈值二值化
_, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
```

**缺点**：
- 光照不均时效果差
- 阴影区域会丢失信息

### 2.2 自适应阈值

```python
# 自适应阈值（局部阈值）
binary = cv2.adaptiveThreshold(
    image,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11,  # 局部窗口大小
    2    # 常数C
)
```

**优点**：
- 对光照不均鲁棒
- 保留局部细节

**缺点**：
- 计算量大
- 参数难调

### 2.3 Otsu阈值

```python
# Otsu自适应阈值
_, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
```

**原理**：自动计算最佳阈值，使得前景和背景的类间方差最大。

## 3. 显著性图二值化

### 3.1 什么是显著性图？

**显著性图（Saliency Map）**：表示图像中每个像素的"显著性"（吸引注意力的程度）。

```
输入图像：             显著性图：
┌────────────┐         ┌────────────┐
│ 仪表盘在   │         │  仪表盘区域 │
│ 图像中央   │   →     │  高亮（白） │
│            │         │  其他区域   │
│            │         │  暗淡（黑） │
└────────────┘         └────────────┘
```

### 3.2 显著性检测算法

```python
# Binarization of significance maps
import cv2
import numpy as np

def compute_saliency(image):
    """
    计算显著性图
    
    Args:
        image: 输入图像 (BGR)
    
    Returns:
        saliency_map: 显著性图 (单通道，0~255)
    """
    # 1. 转换为Lab颜色空间
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    
    # 2. 计算颜色特征的显著性
    l, a, b = cv2.split(lab)
    
    # 3. 高斯模糊（去除高频噪声）
    l_blur = cv2.GaussianBlur(l, (21, 21), 0)
    a_blur = cv2.GaussianBlur(a, (21, 21), 0)
    b_blur = cv2.GaussianBlur(b, (21, 21), 0)
    
    # 4. 计算显著性：原图与模糊图的差
    saliency_l = cv2.absdiff(l, l_blur)
    saliency_a = cv2.absdiff(a, a_blur)
    saliency_b = cv2.absdiff(b, b_blur)
    
    # 5. 合并通道
    saliency = cv2.max(cv2.max(saliency_l, saliency_a), saliency_b)
    
    # 6. 归一化到0~255
    saliency = cv2.normalize(saliency, None, 0, 255, cv2.NORM_MINMAX)
    
    return saliency.astype(np.uint8)

# 使用示例
image = cv2.imread('meter.jpg')
saliency_map = compute_saliency(image)

# 二值化显著性图
_, binary = cv2.threshold(saliency_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
```

### 3.3 显著性图二值化的优势

| 方法 | 优点 | 缺点 |
|------|------|------|
| 全局阈值 | 简单快速 | 对光照不均敏感 |
| 自适应阈值 | 局部适应性强 | 计算量大 |
| Otsu | 自动计算阈值 | 双峰直方图才有效 |
| **显著性图** | **对复杂背景鲁棒** | **需要颜色特征** |

## 4. 代码实现

### 4.1 主流程

```python
# Binarization of significance maps/binarize.py
import cv2
import numpy as np

def binarize(image_path, output_path):
    """
    显著性图二值化
    
    Args:
        image_path: 输入图像路径
        output_path: 输出图像路径
    """
    # 1. 读取图像
    image = cv2.imread(image_path)
    
    # 2. 计算显著性图
    saliency_map = compute_saliency(image)
    
    # 3. 二值化
    _, binary = cv2.threshold(saliency_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 4. 形态学操作（去除噪声）
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)  # 开运算：去除小噪声
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)  # 闭运算：填充小孔
    
    # 5. 保存结果
    cv2.imwrite(output_path, binary)
    
    return binary

# 使用示例
binary = binarize('meter.jpg', 'binary.jpg')
```

### 4.2 效果对比

```
原始图像：             全局阈值：            显著性图二值化：
┌────────────┐         ┌────────────┐        ┌────────────┐
│ 复杂背景   │         │ 部分区域   │        │  仪表盘   │
│ 光照不均   │   →     │ 丢失（黑） │   →    │  完整保留 │
│            │         │ 部分区域   │        │  背景去除 │
│            │         │ 过曝（白） │        │            │
└────────────┘         └────────────┘        └────────────┘
```

## 5. 参数调优

### 5.1 高斯模糊核大小

```python
# 太小：噪声去除不充分
l_blur = cv2.GaussianBlur(l, (5, 5), 0)  # 不推荐

# 适中：噪声去除 + 保留细节
l_blur = cv2.GaussianBlur(l, (21, 21), 0)  # 推荐

# 太大：细节丢失
l_blur = cv2.GaussianBlur(l, (51, 51), 0)  # 不推荐
```

### 5.2 形态学操作核大小

```python
# 去除噪声的核大小
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # 小噪声
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # 中等噪声（推荐）
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))  # 大噪声
```

## 6. 总结

**显著性图二值化**是指针式仪表识别的关键步骤，目的是：
1. 去除复杂背景
2. 保留仪表盘区域
3. 得到干净的二值图像

**关键步骤**：
1. 计算显著性图（颜色特征）
2. Otsu阈值二值化
3. 形态学操作（去除噪声）

**下一步**：指针提取（Pointer-Extraction）
