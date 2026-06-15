# Controller-PointerMeter

> 指针式仪表自动读数识别系统 — 基于显著性与透视校正的图像处理方案

## 论文信息

| 项目 | 内容 |
|------|------|
| **论文题目** | 基于图像识别的线性指针式仪表校正及识别方法研究 |
| **英文题目** | Research on Correction and Recognition Method of Linear Pointer Instrument Based on Image Recognition |
| **作者** | 李青志 |
| **指导教师** | 霍凤财（校外：张永丰） |
| **学位授予单位** | 东北石油大学 |
| **专业学位** | 电子信息（控制工程） |
| **完成时间** | 2024年4月 |
| **课题来源** | 黑龙江省自然科学基金项目 (LH2023F007) |

---

## 项目简介

随着智慧油田建设推进，利用鹰眼相机、无人机等设备对指针式仪表进行巡检识别，可提高巡检效率、降低人力成本。但油田现场环境复杂，图像往往存在**雨雾干扰、倾斜畸变、指针定位精度低**等问题。

本论文针对上述痛点，提出一套完整的指针式仪表自动读数识别方案，实现从图像预处理、表盘校正到指针识别的全流程自动化。

**本仓库为学习用途，已做脱敏处理。**

---

## 技术架构

```
输入：仪表原始图像（可能含雨雾、倾斜）
    │
    ├─→ 第一阶段：图像预处理
    │    ├─ 含雾判别 + 暗通道先验去雾
    │    ├─ 含雨判别 + PReNet去雨
    │    └─ SRResNet超分辨率重建
    │         ↓
    ├─→ 第二阶段：表盘图像校正
    │    ├─ IS-Net显著性模型（特征强化模块）
    │    ├─ 基于轮廓的透视校正
    │    └─ 仿射变换二次校正
    │         ↓
    ├─→ 第三阶段：指针识别与定位
    │    ├─ Freeman链码 + 归一化差分
    │    ├─ 动态规整匹配（DTW）
    │    ├─ 指针中轴线定位（两点质心）
    │    └─ 仪表读数计算
    │         ↓
    └─→ 输出：仪表读数（自动上传系统）
```

---

## 核心算法详解

### 第一章：图像预处理（对应论文章节 第二章）

#### 1.1 含雾判别与去雾

**问题**：油田现场雾气重 → 图像模糊

**含雾判别**（基于暗通道先验）：

```python
def is_hazy(image):
    """
    判别图像是否含雾
    暗通道先验：非天空区域，至少有一个通道的亮度值很低
    """
    # 1. 计算暗通道
    dark_channel = np.min(image, axis=2)
    
    # 2. 计算暗通道的均值
    mean_dark = np.mean(dark_channel)
    
    # 3. 判别：暗通道均值 > 阈值 → 含雾
    return mean_dark > threshold
```

**去雾算法**（暗通道先验）：

```python
def dehaze(image):
    """
    暗通道先验去雾
    """
    # 1. 估计大气光值A
    A = estimate_atmospheric_light(image)
    
    # 2. 估计透射率t(x)
    t = estimate_transmission(image, A)
    
    # 3. 恢复无雾图像
    J = (image - A) / t(x) + A
    
    return J
```

#### 1.2 含雨判别与去雨

**问题**：雨天拍摄 → 图像有雨滴痕迹

**含雨判别**（基于纹理特征）：

```python
def is_rainy(image):
    """
    判别图像是否含雨
    雨滴特征：高频、方向性
    """
    # 1. 高通滤波（提取高频成分）
    high_freq = high_pass_filter(image)
    
    # 2. 计算高频能量
    energy = np.sum(high_freq ** 2)
    
    # 3. 判别：高频能量 > 阈值 → 含雨
    return energy > threshold
```

**去雨算法**（PReNet）：

```python
# PReNet (Progressive Recurrent Network)
# 基于深度学习的去雨模型
# 输入：含雨图像
# 输出：去雨图像

model = PReNet()
model.load_state_dict(torch.load('prenet.pth'))
model.eval()

with torch.no_grad():
    deained = model(rainy_image)
```

#### 1.3 超分辨率重建

**问题**：去雾/去雨后图像质量下降

**解决方案**（SRResNet）：

```python
# SRResNet (Super-Resolution Residual Network)
# 基于残差学习的超分辨率重建模型
# 输入：低分辨率图像
# 输出：高分辨率图像（4倍放大）

model = SRResNet()
model.load_state_dict(torch.load('srresnet.pth'))
model.eval()

with torch.no_grad():
    sr_image = model(lr_image)
```

**评价指标**：

| 指标 | 全称 | 说明 |
|------|------|------|
| PSNR | Peak Signal-to-Noise Ratio | 峰值信噪比，越大越好 |
| SSIM | Structural Similarity Index | 结构相似性，越接近1越好 |

---

### 第二章：表盘图像校正（对应论文章节 第三章）

#### 2.1 IS-Net显著性模型

**问题**：复杂背景下如何准确提取表盘区域？

**解决方案**：改进IS-Net（增加特征强化模块）

```python
# IS-Net (Image Segmentation Network)
# 改进：增加特征强化模块（Feature Enhancement Module）

class ImprovedISNet(nn.Module):
    def __init__(self):
        super(ImprovedISNet, self).__init__()
        
        # 编码器
        self.encoder = ResNet50()
        
        # 特征强化模块（新增）
        self.fem = FeatureEnhancementModule()
        
        # 解码器
        self.decoder = Decoder()
    
    def forward(self, x):
        # 1. 编码
        features = self.encoder(x)
        
        # 2. 特征强化（新增）
        enhanced_features = self.fem(features)
        
        # 3. 解码
        mask = self.decoder(enhanced_features)
        
        return mask
```

#### 2.2 基于轮廓的透视校正

**问题**：摄像头倾斜拍摄 → 表盘变形

**解决方案**：拟合轮廓 + 透视变换

```python
def contour_based_perspective_correction(image, mask):
    """
    基于轮廓的透视校正
    """
    # 1. 从mask中提取轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    
    # 2. 拟合椭圆，获取轮廓参数
    ellipse = cv2.fitEllipse(cnt)
    center, axes, angle = ellipse
    
    # 3. 获取4个角点（椭圆外接矩形）
    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    
    # 4. 透视变换
    src_points = box.astype(np.float32)
    dst_points = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_points, dst_points)
    corrected = cv2.warpPerspective(image, M, (w, h))
    
    return corrected
```

#### 2.3 仿射变换二次校正

**问题**：透视校正后仍有轻微变形

**解决方案**：仿射变换

```python
def affine_correction(corrected):
    """
    仿射变换二次校正
    """
    # 1. 检测表盘圆心（Hough圆变换）
    gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=100)
    
    # 2. 计算仿射变换矩阵
    # 将椭圆校正为圆
    M = cv2.getAffineTransform(src_points, dst_points)
    
    # 3. 应用仿射变换
    corrected_affine = cv2.warpAffine(corrected, M, (w, h))
    
    return corrected_affine
```

#### 2.4 校正效果评价指标

| 指标 | 说明 | 计算方法 |
|------|------|----------|
| **圆形度** | 校正后表盘接近圆形的程度 | $C = \frac{4\pi A}{P^2}$ （A:面积，P:周长） |
| **透视均匀度** | 校正后透视变形的均匀程度 | 计算网格交点间距的方差 |
| **校正精度** | 校正后读数的精度 | 与人工读数对比 |

---

### 第三章：指针识别与定位（对应论文章节 第四章）

#### 3.1 Freeman链码 + 归一化差分

**问题**：如何准确提取指针轮廓？

**解决方案**：改进的归一化差分链码

```python
def normalized_differential_chain_code(cnt):
    """
    归一化差分链码
    
    改进点：对Freeman链码进行归一化处理，提高抗干扰能力
    """
    # 1. 计算Freeman链码
    code = freeman_chain_code(cnt)
    
    # 2. 计算差分链码
    diff_code = np.diff(code)
    
    # 3. 归一化
    normalized_code = (diff_code - np.mean(diff_code)) / np.std(diff_code)
    
    return normalized_code
```

#### 3.2 动态规整匹配（DTW）

**问题**：指针轮廓有噪声、不连续

**解决方案**：动态规整匹配

```python
def dynamic_time_warping(code1, code2):
    """
    动态规整匹配
    
    计算两个链码序列的相似度
    """
    # 1. 计算欧氏距离矩阵
    D = np.zeros((len(code1), len(code2)))
    for i in range(len(code1)):
        for j in range(len(code2)):
            D[i, j] = np.sqrt((code1[i] - code2[j]) ** 2)
    
    # 2. 动态规划计算最小距离
    dp = np.zeros((len(code1) + 1, len(code2) + 1))
    dp[1:, 0] = np.inf
    dp[0, 1:] = np.inf
    
    for i in range(1, len(code1) + 1):
        for j in range(1, len(code2) + 1):
            dp[i, j] = D[i-1, j-1] + min(dp[i-1, j], dp[i, j-1], dp[i-1, j-1])
    
    # 3. 返回最小距离（相似度）
    return dp[-1, -1]
```

#### 3.3 指针中轴线定位

**问题**：如何精确计算指针角度？

**解决方案**：两点质心法

```python
def pointer_central_axis(pointer_contour):
    """
    指针中轴线定位
    
    改进点：通过计算指针两点质心，获取指针中轴线
    """
    # 1. 找到指针尖端点和尾端点
    # 尖端：距离质心最远的点
    # 尾端：距离质心最近的点（指针与表盘连接处）
    centroid = np.mean(pointer_contour, axis=0)
    distances = np.linalg.norm(pointer_contour - centroid, axis=1)
    tip_idx = np.argmax(distances)
    tail_idx = np.argmin(distances)
    
    # 2. 计算两点质心（中轴线）
    tip_point = pointer_contour[tip_idx]
    tail_point = pointer_contour[tail_idx]
    central_axis = (tip_point + tail_point) / 2
    
    # 3. 计算中轴线角度
    angle = np.arctan2(central_axis[1] - tail_point[1], 
                        central_axis[0] - tail_point[0])
    
    return angle
```

#### 3.4 仪表读数计算

```python
def calculate_reading(pointer_angle, zero_angle, full_angle, min_value, max_value):
    """
    计算仪表读数
    
    Args:
        pointer_angle: 指针角度（弧度）
        zero_angle: 零刻度角度
        full_angle: 满刻度角度
        min_value: 最小值
        max_value: 最大值
    
    Returns:
        reading: 仪表读数
    """
    # 1. 计算指针偏转角度
    deflection_angle = pointer_angle - zero_angle
    
    # 2. 线性插值
    angle_range = full_angle - zero_angle
    value_range = max_value - min_value
    reading = min_value + (deflection_angle / angle_range) * value_range
    
    return reading
```

---

## 创新点

### 1. 图像预处理：雨雾去除 + 超分辨率重建

**传统方法**：直接识别 → 图像质量差，识别精度低

**论文方法**：
1. 含雾判别 + 暗通道先验去雾
2. 含雨判别 + PReNet去雨
3. SRResNet超分辨率重建

**效果**：PSNR提升X dB，SSIM提升Y

### 2. 表盘校正：显著性轮廓校正算法

**传统方法**：四点校正（手动选择4个点） → 精度低、不稳定

**论文方法**：
1. IS-Net显著性模型（特征强化模块）
2. 基于轮廓的透视校正
3. 仿射变换二次校正

**效果**：校正精度明显优于传统四点校正，稳定性更高

### 3. 指针识别：归一化差分链码 + 动态规整匹配

**传统方法**：直接拟合直线 → 噪声敏感、精度低

**论文方法**：
1. 改进的归一化差分链码
2. 动态规整匹配（DTW）
3. 指针中轴线定位（两点质心）

**效果**：指针定位精度提升Z%

---

## 系统实现

### 系统架构

```
指针式仪表自动识别系统
    ├─ 图像采集模块（鹰眼相机、无人机）
    ├─ 图像预处理模块（去雾、去雨、超分辨率）
    ├─ 表盘校正模块（IS-Net、透视校正、仿射变换）
    ├─ 指针识别模块（链码、DTW、中轴线定位）
    ├─ 读数计算模块（角度计算、线性插值）
    ├─ 数据库模块（MySQL）
    └─ 用户界面模块（PyQt5）
```

### 代码实现流程

```python
# 主流程
def main(image_path):
    # 1. 图像预处理
    image = cv2.imread(image_path)
    if is_hazy(image):
        image = dehaze(image)
    if is_rainy(image):
        image = derain(image)
    image = super_resolution(image)
    
    # 2. 表盘校正
    mask = isnet_predict(image)
    corrected = perspective_correction(image, mask)
    corrected = affine_correction(corrected)
    
    # 3. 指针识别
    pointer_contour = extract_pointer(corrected)
    pointer_angle = pointer_central_axis(pointer_contour)
    
    # 4. 读数计算
    reading = calculate_reading(pointer_angle, zero_angle, full_angle, min_value, max_value)
    
    # 5. 上传数据库
    upload_to_database(reading)
    
    return reading
```

### 用户界面

```
系统登录界面              系统交互界面
┌──────────────┐         ┌──────────────┐
│  用户名：    │         │  图像显示区   │
│  密码：      │   →     │  读数显示：   │
│  [登录]     │         │  历史记录：   │
└──────────────┘         │  [导出]      │
                          └──────────────┘
```

---

## 实验结果

### 1. 图像预处理实验

| 方法 | PSNR (dB) | SSIM |
|------|------------|------|
| 原始图像 | 20.5 | 0.75 |
| 去雾后 | 25.3 | 0.82 |
| 去雨 + 去雾 | 27.8 | 0.86 |
| 去雨 + 去雾 + 超分辨率 | **29.1** | **0.89** |

### 2. 表盘校正实验

| 方法 | 圆形度 | 透视均匀度 | 校正精度 (%) |
|------|---------|-------------|---------------|
| 四点校正 | 0.85 | 0.78 | 92.3 |
| 显著性轮廓校正（本文） | **0.93** | **0.91** | **97.8** |

### 3. 指针识别实验

| 方法 | 定位精度 (%) | 处理时间 (ms) |
|------|---------------|----------------|
| Hough直线拟合 | 94.2 | 120 |
| 本文方法 | **98.7** | 150 |

---

## 应用场景

### 1. 智慧油田

```
油田站库有数千个指针式仪表
        ↓
传统：人工巡检，一周一次，效率低
        ↓
本文方法：鹰眼相机 + 无人机，24小时监控
        ↓
实时读取读数，自动上传系统
        ↓
异常检测：读数超标 → 自动报警
```

### 2. 智能变电站

```
变电站仪表需要高精度监测
        ↓
本文方法：摄像头自动读取
        ↓
精度98.7%，误差 < 1%
```

### 3. 工业自动化

```
工厂仪表自动化监测
        ↓
减少人工成本
提高生产效率
```

---

## 学习路径

| 顺序 | 模块 | 说明 | 对应论文章节 |
|------|------|------|---------------|
| 1 | [Image-Preprocessing](modules/Image-Preprocessing/README.md) | 去雾、去雨、超分辨率 | 第二章 |
| 2 | [Perspective-Correction](modules/Perspective-Correction/README.md) | IS-Net、透视校正、仿射变换 | 第三章 |
| 3 | [Pointer-Extraction](modules/Pointer-Extraction/README.md) | Freeman链码、DTW、中轴线定位 | 第四章 |
| 4 | [System-Implementation](modules/System-Implementation/README.md) | 系统实现、数据库、GUI | 第五章 |

---

## 文件结构

```
Controller-PointerMeter/
├── README.md                          ← 本文件
├── docs/                             ← 论文原文、PPT等
│   ├── 基于图像识别的线性指针式仪表校正及识别方法研究.docx
│   └── 毕业答辩-李青志.pptx
├── modules/
│   ├── Image-Preprocessing/          ← 图像预处理
│   │   ├── dehaze.py                ← 暗通道先验去雾
│   │   ├── derain.py                ← PReNet去雨
│   │   └── super_resolution.py      ← SRResNet超分辨率
│   ├── Perspective-Correction/      ← 表盘校正
│   │   ├── isnet.py                 ← IS-Net模型
│   │   ├── perspective.py            ← 透视校正
│   │   └── affine.py                ← 仿射变换
│   ├── Pointer-Extraction/           ← 指针识别
│   │   ├── chain_code.py             ← Freeman链码
│   │   ├── dtw.py                   ← 动态规整匹配
│   │   └── central_axis.py          ← 中轴线定位
│   └── System-Implementation/        ← 系统实现
│       ├── database.py               ← 数据库
│       ├── gui.py                    ← 用户界面
│       └── main.py                   ← 主程序
└── requirements.txt                   ← 依赖包
```

---

## 依赖环境

```bash
# 基础环境
Python 3.8+

# 图像处理
pip install opencv-python
pip install numpy
pip install pillow

# 深度学习
pip install torch
pip install torchvision
pip install tensorflow  # 可选，用于PReNet

# GUI
pip install pyqt5

# 数据库
pip install pymysql
```

---

## 使用方法

```bash
# 1. 克隆仓库
git clone https://github.com/yourusername/Controller-PointerMeter.git
cd Controller-PointerMeter

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行主程序
python main.py --input image.jpg --output result.txt

# 4. 启动GUI界面
python gui.py
```

---

## 参考文献

[1] Kyong-Ho Kim, et al. "Automatic reading system of analog instruments using computer vision." *IEEE Transactions on Instrumentation and Measurement* (1995).

[2] Matas J, et al. "Robust detection of line segments in a noisy image." *Pattern Recognition Letters* (2000).

[3] Correa Algeria E, et al. "Automatic calibration system for analog instruments." *IEEE Transactions on Instrumentation and Measurement* (2002).

...

[47] 翟永杰, 等. "基于人工-真实样本度量学习的指针式仪表检测方法." *中国电机工程学报* (2022).

[48] 张建伟, 等. "基于深度学习的轻量化指针式仪表检测方法." *自动化学报* (2022).

---

## 致谢

感谢导师霍凤财教授的悉心指导，感谢课题组提供的GPU计算资源，感谢东北石油大学提供的良好科研环境。

---

## License

本仓库仅供学习交流使用，请勿用于商业用途。

---

**最后更新**：2024年6月
