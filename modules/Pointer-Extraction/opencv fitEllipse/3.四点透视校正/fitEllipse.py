import cv2
import numpy as np

# 读取图像并获取其行数、列数和通道数
img = cv2.imread('1411.jpg')
rows, cols, ch = img.shape

# 设置Canny边缘检测参数
Ksize = 3
L2g = True
edge = cv2.Canny(img, 50, 200, apertureSize=Ksize, L2gradient=L2g)

# 查找图像中的轮廓
contours, hierarchy = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 在原图上绘制轮廓
dst = img.copy()
cv2.drawContours(dst, contours, -1, (0, 255, 0), 1)

# 根据轮廓面积对轮廓列表进行排序
contours = sorted(contours, key=cv2.contourArea, reverse=True)

# 提取最大轮廓
cnt = contours[0]

# 拟合椭圆
ellipse = cv2.fitEllipse(cnt)
cv2.ellipse(dst, ellipse, (0, 0, 255), 2)
print(ellipse)
cv2.imshow("dst", dst)
cv2.waitKey()

##################################   四点校正    #########################################

# 获取椭圆拟合结果的四个顶点坐标
rect = cv2.boxPoints(ellipse)
rect = np.int0(rect)

# 放大倍率和中心点坐标计算
enlarge_ratio = 1.1
rect_center = rect.sum(axis=0) / 4
rect_enlarge = rect_center + enlarge_ratio * (rect - rect_center)

# 计算顶点和边界的和以及差，以确定校正后的四个点
s = rect_enlarge.sum(axis=1)
pts = rect_enlarge[np.argmin(s)]
pe = rect_enlarge[np.argmax(s)]
diff = np.diff(rect_enlarge, axis=1)
pb = rect_enlarge[np.argmin(diff)]
pd = rect_enlarge[np.argmax(diff)]

# 校正前后的点坐标映射关系
src = np.array([pts, pb, pe, pd], dtype=np.float32)
dst = np.array([[0, 0], [400, 0], [400, 400], [0, 400]], dtype=np.float32)

# 获取透视变换矩阵并应用透视变换
M = cv2.getPerspectiveTransform(src, dst)
dst = cv2.warpPerspective(img, M, (400, 400))
cv2.imshow("dst", dst)
cv2.waitKey()

# 反转过来以进行角度校正
delta_angle = -15.966873168945312   ##########，上半部分代码，控制带会给出
center_x, center_y = int(dst.shape[1] / 2), int(dst.shape[0] / 2)
M = cv2.getRotationMatrix2D((center_x, center_y), -delta_angle, 1.0)
dst = cv2.warpAffine(dst, M, (dst.shape[1], dst.shape[0]))
cv2.imshow("dst", dst)
cv2.waitKey()

# 保存结果图像
cv2.imwrite("14110.jpg", dst)
cv2.waitKey()
