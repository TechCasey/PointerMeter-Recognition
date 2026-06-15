import numpy as np
from math import pi
import cv2

###############################   提取轮廓    ######################################
img = cv2.imread('14.jpg')
rows, cols, ch = img.shape
# 设置Canny边缘检测参数
Ksize = 3
L2g = True
edge = cv2.Canny(img, 50, 200, apertureSize=Ksize, L2gradient=L2g)
# 查找轮廓
contours, hierarchy = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# 在原图上绘制轮廓
dst = img.copy()
cv2.drawContours(dst, contours, -1, (0, 255, 0), 1)
# 根据轮廓面积排序轮廓列表
contours = sorted(contours, key=cv2.contourArea, reverse=True)
# 提取最大轮廓
cnt = contours[0]

#################################   拟合椭圆  ###########################
ellipse = cv2.fitEllipse(cnt)
cv2.ellipse(dst, ellipse, (0, 0, 255), 2)
print(ellipse)
cv2.imshow("dst", dst)
cv2.waitKey()
# 计算中心点的偏移量，并将图像平移到椭圆的中心
ellipse_center_x, ellipse_center_y = int(ellipse[0][0]), int(ellipse[0][1])
center_x, center_y = int(cols / 2), int(rows / 2)
shift_x, shift_y = center_x - ellipse_center_x, center_y - ellipse_center_y
M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
dst = cv2.warpAffine(dst, M, (cols, rows))
cv2.imshow("dst", dst)
cv2.waitKey()
# 修正椭圆角度
center, axes, angle = ellipse
center_x, center_y = int(center[0]), int(center[1])
major_axis, minor_axis = axes
angle = angle - 90 if major_axis < minor_axis else angle
angle_rad = angle * np.pi / 180.0
# 计算旋转后的椭圆主轴端点坐标
cos_val = np.cos(angle_rad)
sin_val = np.sin(angle_rad)
x1 = int(center_x + major_axis / 2 * cos_val)
y1 = int(center_y + major_axis / 2 * sin_val)
x2 = int(center_x - major_axis / 2 * cos_val)
y2 = int(center_y - major_axis / 2 * sin_val)
# # 在图像上绘制旋转后的椭圆主轴
# cv2.line(dst, (x1, y1), (x2, y2), (255, 0, 0), 2)
# cv2.imshow("dst", dst)
# cv2.waitKey()
# 计算角度差并进行旋转修正
angle_deg = np.abs(angle)
if angle_deg > 90:
    angle_deg = 180 - angle_deg
delta_angle = angle_deg - 90
print("Delta Angle:", delta_angle)
# 获取旋转矩阵并应用透视变换
M = cv2.getRotationMatrix2D((center_x, center_y), delta_angle, 1.0)
dst = cv2.warpAffine(dst, M, (cols, rows))
cv2.imshow("dst", dst)
cv2.imwrite("141.jpg", dst)
cv2.waitKey()
#################### 完成椭圆正视于操作    ###########################


__all__ = ["load_image", "get_rad", "show_image", "save_image", "crop_roi"]
def load_image(img_path, shape=None):
    img = cv2.imread(img_path)
    if shape is not None:
        img = cv2.resize(img, shape)
    return img
def save_image(img_path, img):
    cv2.imwrite(img_path, img)
def show_image(name, image):
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(name, 720, 720)
    cv2.imshow(name, image)
    cv2.waitKey(0)
def get_rad(theta, phi, gamma):
    return (deg_to_rad(theta),
            deg_to_rad(phi),
            deg_to_rad(gamma))
def get_deg(rtheta, rphi, rgamma):
    return (rad_to_deg(rtheta),
            rad_to_deg(rphi),
            rad_to_deg(rgamma))
def deg_to_rad(deg):
    return deg * pi / 180.0
def rad_to_deg(rad):
    return rad * 180.0 / pi
def crop_roi(img, gray=False):
    if gray:
        grey = img
    else:
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(grey, 10, 255, cv2.THRESH_BINARY)
    out = cv2.findContours(thresh, 1, 2)
    cnt = out[0]
    x, y, w, h = cv2.boundingRect(cnt)
    crop = img[y:y+h, x:x+w]
    return crop
