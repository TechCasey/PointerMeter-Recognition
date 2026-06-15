# Instrument-Recognition - 仪表识别

## 1. 问题背景

**为什么需要仪表识别？**

指针式仪表种类繁多：
- 圆形仪表（压力表、温度计）
- 方形仪表（电压表、电流表）
- 多指针仪表（多功能仪表）

**目标**：自动识别仪表类型和读数。

```
输入：仪表图像            输出：仪表读数
┌────────────┐         ┌────────────┐
│    ○       │         │    72.5     │
│   －－－   │   →     │    (MPa)   │
│             │         │             │
└────────────┘         └────────────┘
```

## 2. IS-Net（图像分割网络）

### 2.1 什么是IS-Net？

**IS-Net**（Image Segmentation Network）是一种**图像分割网络**，用于从复杂背景中分割出仪表区域。

```
输入图像：             分割结果：
┌────────────┐         ┌────────────┐
│ 复杂背景   │         │  仪表区域   │
│ 仪表盘     │   →     │  (白色)   │
│ 管道       │         │  背景     │
│ 设备       │         │  (黑色)   │
└────────────┘         └────────────┘
```

### 2.2 网络结构

**IS-Net基于U-Net**：

```
输入图像 (3, H, W)
    │
    ├─→ 编码器（下采样）
    │    ├─ Conv2d + ReLU
    │    ├─ MaxPooling
    │    └─ 重复4次
    │
    ├─→ 瓶颈层
    │    └─ 最丰富的特征
    │
    ├─→ 解码器（上采样）
    │    ├─ UpConv2d
    │    ├─ Skip connection（跳跃连接）
    │    └─ 重复4次
    │
    └─→ 输出掩码 (1, H, W)
         └─ Sigmoid激活
```

### 2.3 代码实现

```python
# IS-Net/IS-Net/models/isnet.py
import torch
import torch.nn as nn

class ISNet(nn.Module):
    def __init__(self):
        super(ISNet, self).__init__()
        
        # 编码器
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
            # ... 重复4次
        )
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            # ... 重复4次
        )
        
        # 输出层
        self.output = nn.Conv2d(64, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # 编码
        x = self.encoder(x)
        
        # 解码
        x = self.decoder(x)
        
        # 输出
        x = self.output(x)
        x = self.sigmoid(x)
        
        return x

# 使用示例
model = ISNet()
model.load_state_dict(torch.load('isnet.pth'))
model.eval()

image = cv2.imread('meter.jpg')
image = cv2.resize(image, (256, 256))
image = image.transpose(2, 0, 1)  # HWC → CHW
image = torch.from_numpy(image).unsqueeze(0).float()

with torch.no_grad():
    mask = model(image)

mask = mask.squeeze().numpy()
mask = (mask > 0.5).astype(np.uint8) * 255
cv2.imwrite('mask.jpg', mask)
```

## 3. 仪表读数识别

### 3.1 传统方法（基于规则）

**步骤**：
1. 透视校正
2. 图像二值化
3. 指针提取
4. 计算指针角度
5. 根据角度计算读数

```python
# recognition/recognize.py
import cv2
import numpy as np

def recognize_meter(image):
    """
    识别仪表读数（传统方法）
    
    Args:
        image: 仪表图像
    
    Returns:
        reading: 仪表读数
    """
    # 1. 透视校正
    corrected = perspective_correction(image)
    
    # 2. 图像二值化
    binary = binarize(corrected)
    
    # 3. 指针提取
    pointer_angle = extract_pointer(binary)
    
    # 4. 计算读数
    reading = calc_reading(pointer_angle, 0, 270, 0, 100)
    
    return reading
```

### 3.2 深度学习方法（CNN）

**步骤**：
1. 图像分割（IS-Net）
2. 裁剪仪表区域
3. CNN分类/回归

```python
# recognition-master仪表读数识别/recognition-master/model.py
import torch
import torch.nn as nn

class MeterReader(nn.Module):
    def __init__(self):
        super(MeterReader, self).__init__()
        
        # 特征提取（ResNet50）
        self.backbone = torchvision.models.resnet50(pretrained=True)
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # 回归头
        self.regressor = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 1)  # 输出读数
        )
    
    def forward(self, x):
        # 特征提取
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        
        # 回归
        reading = self.regressor(features)
        
        return reading

# 训练
model = MeterReader()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(100):
    for images, labels in dataloader:
        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# 推理
model.eval()
with torch.no_grad():
    reading = model(image)
    print(f"仪表读数: {reading.item():.2f}")
```

## 4. 代码实现

### 4.1 完整流程

```python
# recognition-master仪表读数识别/recognition-master/predict.py
import cv2
import numpy as np
import torch

def predict_reading(image_path, model_path):
    """
    预测仪表读数
    
    Args:
        image_path: 图像路径
        model_path: 模型路径
    
    Returns:
        reading: 仪表读数
    """
    # 1. 读取图像
    image = cv2.imread(image_path)
    
    # 2. 图像分割（IS-Net）
    mask = segment_instrument(image)
    
    # 3. 裁剪仪表区域
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    roi = image[y:y+h, x:x+w]
    
    # 4. 透视校正
    corrected = perspective_correction(roi)
    
    # 5. 图像二值化
    binary = binarize(corrected)
    
    # 6. 指针提取
    pointer_angle = extract_pointer(binary)
    
    # 7. CNN预测读数
    model = torch.load(model_path)
    model.eval()
    
    roi_tensor = preprocess(roi)
    with torch.no_grad():
        reading = model(roi_tensor)
    
    return reading.item()

# 使用示例
reading = predict_reading('meter.jpg', 'model.pth')
print(f"仪表读数: {reading:.2f}")
```

## 5. 数据集

### 5.1 训练数据

**需要标注**：
- 仪表图像
- 仪表掩码（分割标签）
- 仪表读数（回归标签）

```
数据集结构：
dataset/
├── images/
│   ├── train/
│   │   ├── 0001.jpg
│   │   ├── 0002.jpg
│   │   └── ...
│   └── test/
│       ├── 1001.jpg
│       └── ...
├── masks/
│   ├── train/
│   │   ├── 0001.png
│   │   └── ...
│   └── test/
│       └── ...
└── labels/
    ├── train.txt  # 每行：0001.jpg, 72.5
    └── test.txt
```

### 5.2 数据增强

```python
# 数据增强
transforms = torchvision.transforms.Compose([
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.RandomRotation(10),
    torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

## 6. 总结

**仪表识别**是指针式仪表自动读表的最终目标，目的是：
1. 分割仪表区域（IS-Net）
2. 提取指针（Freeman链码 + 椭圆拟合）
3. 计算读数（CNN回归）

**关键步骤**：
1. 图像分割（IS-Net）
2. 指针提取
3. 读数识别（CNN）

**应用场景**：
- 工业仪表自动巡检
- 智能变电站
- 无人化工厂
