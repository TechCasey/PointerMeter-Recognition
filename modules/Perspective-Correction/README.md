# Perspective-Correction - 透视校正

## 1. 问题背景

**为什么需要透视校正？**

摄像头拍摄仪表时，往往不是正对仪表盘，而是有一定的倾斜角度。这会导致：
- 仪表盘变形（梯形畸变）
- 指针位置计算错误
- 读数精度下降

```
正面拍摄：          倾斜拍摄：
┌──────┐            ┌─────────┐
│  ○   │    →      │    ○    │
│ －   │            │     －－  │
└──────┘            └─────────┘
  (正常)               (变形)
```

## 2. 透视变换原理

### 2.1 透视变换矩阵

```python
import cv2
import numpy as np

# 原始图像中的4个点（四边形）
src_points = np.array([
    [x1, y1],  # 左上
    [x2, y2],  # 右上
    [x3, y3],  # 右下
    [x4, y4]    # 左下
], dtype=np.float32)

# 目标图像中的4个点（矩形）
dst_points = np.array([
    [0, 0],      # 左上
    [w, 0],      # 右上
    [w, h],      # 右下
    [0, h]       # 左下
], dtype=np.float32)

# 计算透视变换矩阵
M = cv2.getPerspectiveTransform(src_points, dst_points)

# 应用透视变换
corrected = cv2.warpPerspective(image, M, (w, h))
```

### 2.2 如何获取4个点？

**手动标注**：
```python
# 在图像上点击4个点
points = []

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        cv2.circle(image, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow('image', image)

cv2.imshow('image', image)
cv2.setMouseCallback('image', mouse_callback)
cv2.waitKey(0)
```

**自动检测**：
```python
# 通过轮廓检测自动获取4个角点
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150)
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 找最大的轮廓（仪表盘）
cnt = max(contours, key=cv2.contourArea)

# 近似多边形
epsilon = 0.02 * cv2.arcLength(cnt, True)
approx = cv2.approxPolyDP(cnt, epsilon, True)

# 如果是四边形，则获取4个角点
if len(approx) == 4:
    src_points = approx.reshape(4, 2).astype(np.float32)
```

## 3. 3D透视校正

### 3.1 为什么需要3D校正？

如果摄像头不仅倾斜，还有**旋转**，那么2D透视变换就不够了，需要3D校正。

```
2D变换：仅校正平移 + 倾斜
3D变换：校正平移 + 倾斜 + 旋转
```

### 3.2 3D变换原理

```python
# 3D-transform-master
import cv2
import numpy as np

# 相机内参矩阵
K = np.array([
    [fx, 0,  cx],
    [0,  fy, cy],
    [0,  0,  1]
])

# 相机畸变参数
dist_coeffs = np.array([k1, k2, p1, p2, k3])

# 外参：旋转矩阵R + 平移向量T
R = ...  # 3x3旋转矩阵
T = ...  # 3x1平移向量

# 校正：去除畸变 + 正面化
corrected = cv2.undistort(image, K, dist_coeffs)
```

## 4. 代码实现

### 4.1 主流程

```python
# 3Dtransform-master/perspective_correction.py
import cv2
import numpy as np

def perspective_correction(image, src_points):
    """
    透视校正
    
    Args:
        image: 原始图像
        src_points: 4个角点坐标
    
    Returns:
        corrected: 校正后的图像
    """
    # 1. 定义目标点（矩形）
    h, w = image.shape[:2]
    dst_points = np.array([
        [0, 0],
        [w, 0],
        [w, h],
        [0, h]
    ], dtype=np.float32)
    
    # 2. 计算透视变换矩阵
    M = cv2.getPerspectiveTransform(src_points, dst_points)
    
    # 3. 应用变换
    corrected = cv2.warpPerspective(image, M, (w, h))
    
    return corrected

# 使用示例
image = cv2.imread('meter.jpg')
src_points = np.array([[10, 20], [300, 30], [310, 400], [20, 390]], dtype=np.float32)
corrected = perspective_correction(image, src_points)
cv2.imwrite('corrected.jpg', corrected)
```

## 5. 效果对比

```
校正前：                校正后：
┌────────────┐         ┌────────────┐
│   ○        │         │    ○       │
│      ──    │   →     │   ─────   │
│         ┘  │         │         ┘  │
└────────────┘         └────────────┘
 (梯形变形)             (矩形正常)
```

## 6. 关键点

### 6.1 角点选择

**必须按顺时针或逆时针顺序**！

```python
# 错误顺序：
src_points = [
    [x2, y2],  # 右上
    [x1, y1],  # 左上（顺序错了！）
    ...
]

# 正确顺序（顺时针）：
src_points = [
    [x1, y1],  # 左上
    [x2, y2],  # 右上
    [x3, y3],  # 右下
    [x4, y4]   # 左下
]
```

### 6.2 图像大小选择

**目标图像大小**决定了校正的精度：

```python
# 太小：精度低
(w, h) = (200, 200)  # 不推荐

# 适中：精度适中
(w, h) = (500, 500)  # 推荐

# 太大：计算慢
(w, h) = (2000, 2000)  # 不推荐
```

## 7. 总结

**透视校正**是指针式仪表识别的第一步，目的是将倾斜拍摄的仪表盘校正为正面视图。

**关键步骤**：
1. 检测仪表盘的4个角点
2. 计算透视变换矩阵
3. 应用变换，得到正面视图

**下一步**：图像二值化（Image-Binarization）
