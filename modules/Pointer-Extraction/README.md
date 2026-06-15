# Pointer-Extraction - 指针提取

## 1. 问题背景

**为什么需要提取指针？**

指针式仪表的读数是由**指针位置**决定的。要自动识别读数，必须：
1. 从图像中提取指针轮廓
2. 计算指针方向
3. 根据方向计算读数

```
仪表盘：               指针提取后：
┌────────────┐         ┌────────────┐
│    ○       │         │    ○       │
│   －       │   →     │   －－－   │ (指针轮廓)
│             │         │             │
└────────────┘         └────────────┘
```

## 2. Freeman链码

### 2.1 什么是Freeman链码？

**Freeman链码**是一种**轮廓表示方法**，用8个方向编码轮廓的走向。

```
方向编码（8方向）：
       3  2  1
        \ | /
     4 -- ○ -- 0
        / | \
       5  6  7
```

### 2.2 算法原理

```python
# freeman-单指针链码获取/单指针链码获取.py
import cv2 as cv
import numpy as np

def chain_code(cnt):
    """
    计算轮廓的Freeman链码
    
    Args:
        cnt: 轮廓点集 (N, 2)
    
    Returns:
        code: Freeman链码 (N-1,)
    """
    # 1. 计算相邻点的差分
    diff_cnt = np.diff(cnt, axis=0)
    
    # 2. 将差分映射为方向编码
    # 方向映射表：
    #   (1,0):0, (1,1):1, (0,1):2, (-1,1):3,
    #   (-1,0):4, (-1,-1):5, (0,-1):6, (1,-1):7
    dic = {
        (1, 0): 0, (1, 1): 1, (0, 1): 2, (-1, 1): 3,
        (-1, 0): 4, (-1, -1): 5, (0, -1): 6, (1, -1): 7
    }
    
    # 3. 转换差分为方向编码
    direction = [tuple(x) for x in diff_cnt]
    code = np.array([dic[d] for d in direction])
    
    return code

# 使用示例
image = cv2.imread('meter.jpg', cv2.IMREAD_COLOR)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

for c in contours:
    cnt = np.squeeze(c)
    
    # 确保轮廓是闭合的（首尾相连）
    cnt = np.concatenate([cnt, cnt[0:1]], axis=0)
    
    if len(cnt) > 20:  # 过滤小轮廓
        freeman_code = chain_code(cnt)
        print(f"链码长度: {len(freeman_code)}")
        print(f"链码: {freeman_code}")
        
        # 绘制轮廓
        for i in range(1, len(cnt)):
            cv2.line(image, tuple(cnt[i-1]), tuple(cnt[i]), (0, 0, 255), 2)

cv2.imwrite('output.jpg', image)
```

### 2.3 Freeman链码的应用

**1. 指针方向计算**

```python
# 根据链码计算指针方向
def calc_pointer_direction(code):
    """
    根据Freeman链码计算指针方向
    
    Args:
        code: Freeman链码 (N-1,)
    
    Returns:
        angle: 指针角度（度）
    """
    # 统计各方向的出现次数
    hist = np.bincount(code, minlength=8)
    
    # 主要方向 = 出现次数最多的方向
    main_direction = np.argmax(hist)
    
    # 转换为角度
    angle = main_direction * 45  # 每个方向45度
    
    return angle
```

**2. 指针长度计算**

```python
# 链码长度 = 指针长度（近似）
pointer_length = len(code)
```

**3. 指针曲率计算**

```python
# 链码的变化率 = 指针曲率
def calc_curvature(code):
    diff = np.diff(code)
    curvature = np.mean(np.abs(diff))
    return curvature
```

## 3. 椭圆拟合

### 3.1 为什么需要椭圆拟合？

Freeman链码提取的轮廓可能：
- 不完整（遮挡、噪声）
- 有毛刺（二值化噪声）

**椭圆拟合**可以：
- 拟合完整的指针形状
- 去除毛刺
- 得到精确的指针方向和中心

### 3.2 算法原理

```python
# opencv fitEllipse
import cv2
import numpy as np

def fit_pointer_ellipse(contour):
    """
    椭圆拟合指针
    
    Args:
        contour: 指针轮廓 (N, 1, 2)
    
    Returns:
        center: 椭圆中心 (x, y)
        axes: 轴长 (major_axis, minor_axis)
        angle: 旋转角度（度）
    """
    # 1. 椭圆拟合
    ellipse = cv2.fitEllipse(contour)
    
    # 2. 解析结果
    center = ellipse[0]  # (x, y)
    axes = ellipse[1]    # (width, height)
    angle = ellipse[2]    # 旋转角度
    
    return center, axes, angle

# 使用示例
contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

for c in contours:
    if len(c) >= 5:  # 椭圆拟合需要至少5个点
        center, axes, angle = fit_pointer_ellipse(c)
        
        # 绘制椭圆
        cv2.ellipse(image, (int(center[0]), int(center[1])),
                   (int(axes[0]/2), int(axes[1]/2)), angle, 0, 360,
                   (0, 255, 0), 2)
        
        print(f"指针中心: {center}")
        print(f"指针方向: {angle}度")
```

### 3.3 指针方向计算

```python
# 根据椭圆角度计算指针方向
def get_pointer_direction(angle, axes):
    """
    根据椭圆角度计算指针方向
    
    Args:
        angle: 椭圆旋转角度（度）
        axes: 轴长 (major_axis, minor_axis)
    
    Returns:
        pointer_angle: 指针方向（度）
    """
    # 指针方向 = 长轴方向
    # 椭圆角度表示的是长轴相对于水平方向的旋转角度
    pointer_angle = angle
    
    return pointer_angle

# 计算读数
def calc_reading(pointer_angle, scale_start, scale_end, value_start, value_end):
    """
    根据指针角度计算读数
    
    Args:
        pointer_angle: 指针角度（度）
        scale_start: 刻度起始角度
        scale_end: 刻度结束角度
        value_start: 起始值
        value_end: 结束值
    
    Returns:
        reading: 仪表读数
    """
    # 角度归一化
    angle_norm = (pointer_angle - scale_start) / (scale_end - scale_start)
    
    # 线性插值
    reading = value_start + angle_norm * (value_end - value_start)
    
    return reading
```

## 4. 代码实现

### 4.1 完整流程

```python
# opencv fitEllipse/指针识别.py
import cv2
import numpy as np

def extract_pointer(image):
    """
    提取指针
    
    Args:
        image: 输入图像
    
    Returns:
        pointer_angle: 指针角度
        pointer_center: 指针中心
    """
    # 1. 预处理
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    
    # 2. 形态学操作（去除噪声）
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    # 3. 轮廓检测
    contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    # 4. 筛选指针轮廓（最长轮廓）
    pointer_contour = max(contours, key=cv2.contourArea)
    
    # 5. Freeman链码
    freeman_code = chain_code(pointer_contour)
    
    # 6. 椭圆拟合
    if len(pointer_contour) >= 5:
        center, axes, angle = fit_pointer_ellipse(pointer_contour)
        
        # 7. 计算指针方向
        pointer_angle = get_pointer_direction(angle, axes)
        
        return pointer_angle, center
    
    return None, None

# 使用示例
image = cv2.imread('meter.jpg')
pointer_angle, pointer_center = extract_pointer(image)

if pointer_angle is not None:
    reading = calc_reading(pointer_angle, 0, 270, 0, 100)
    print(f"指针角度: {pointer_angle}度")
    print(f"仪表读数: {reading}")
```

## 5. 效果对比

```
原图：                 指针提取后：
┌────────────┐         ┌────────────┐
│    ○       │         │    ○       │
│   ＼       │   →     │   ＼＿＿   │ (拟合椭圆)
│             │         │             │
└────────────┘         └────────────┘

Freeman链码：          椭圆拟合：
  不连续、有毛刺        连续、光滑
```

## 6. 总结

**指针提取**是指针式仪表识别的核心步骤，目的是：
1. 提取指针轮廓（Freeman链码）
2. 拟合指针形状（椭圆拟合）
3. 计算指针方向

**关键步骤**：
1. Freeman链码提取轮廓
2. 椭圆拟合得到指针方向和中心
3. 根据方向计算读数

**下一步**：仪表识别（Instrument-Recognition）
