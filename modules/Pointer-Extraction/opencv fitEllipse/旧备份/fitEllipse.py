import os
import cv2
import numpy as np

# Get the current working directory
current_directory = os.path.dirname(os.path.abspath(__file__))
dataset_folder = os.path.join(current_directory, "your_dataset")
result_folder = os.path.join(current_directory, "your_dataset_result")

# Create the result folder if it doesn't exist
if not os.path.exists(result_folder):
    os.makedirs(result_folder)

# Loop through all image files in the dataset folder
for img_filename in os.listdir(dataset_folder):
    if img_filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        # Read the input image
        img_path = os.path.join(dataset_folder, img_filename)
        img = cv2.imread(img_path)
        rows, cols, ch = img.shape

        # Setting Canny edge detection parameters
        Ksize = 3
        L2g = True
        edge = cv2.Canny(img, 50, 200, apertureSize=Ksize, L2gradient=L2g)
        # 在边缘检测图像中查找轮廓
        contours, hierarchy = cv2.findContours(edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # 创建原始图像的副本以绘制轮廓
        dst = img.copy()
        # 在图像上使用绿色绘制检测到的轮廓
        cv2.drawContours(dst, contours, -1, (0, 255, 0), 1)
        # 按轮廓面积降序对轮廓进行排序
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        # 选择最大的轮廓
        cnt = contours[0]
        # 对选择的轮廓进行椭圆拟合
        ellipse = cv2.fitEllipse(cnt)
        # 在图像上使用红色绘制拟合的椭圆
        cv2.ellipse(dst, ellipse, (0, 0, 255), 2)
        # 打印拟合椭圆的参数
        print(ellipse)
        # 显示带有轮廓和拟合椭圆的图像
        cv2.imshow("dst", dst)
        cv2.waitKey()

        ####################          图像移动到中心         #####################
        # 计算重新定位椭圆到图像中心所需的平移
        ellipse_center_x, ellipse_center_y = int(ellipse[0][0]), int(ellipse[0][1])
        shift_x, shift_y = int(cols / 2) - ellipse_center_x, int(rows / 2) - ellipse_center_y
        # 创建平移图像的仿射变换矩阵
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        # 应用仿射变换到图像
        dst = cv2.warpAffine(dst, M, (cols, rows))
        # 显示平移后的图像
        cv2.imshow("dst", dst)
        cv2.waitKey()

        ##########################      图像旋转正视于       #############################
        # 提取拟合椭圆的参数
        center, axes, angle = ellipse
        center_x, center_y = int(center[0]), int(center[1])
        major_axis, minor_axis = axes
        # 调整角度以确保在-90到90度范围内
        angle = angle - 90 if major_axis < minor_axis else angle
        angle_rad = angle * np.pi / 180.0
        # 计算主轴两端点的新坐标
        cos_val = np.cos(angle_rad)
        sin_val = np.sin(angle_rad)
        x1 = int(center_x + major_axis / 2 * cos_val)
        y1 = int(center_y + major_axis / 2 * sin_val)
        x2 = int(center_x - major_axis / 2 * cos_val)
        y2 = int(center_y - major_axis / 2 * sin_val)
        # 在图像上使用蓝色绘制主轴
        cv2.line(dst, (x1, y1), (x2, y2), (255, 0, 0), 2)
        # 显示带有主轴的图像
        cv2.imshow("dst", dst)
        cv2.waitKey()
        # 计算旋转角度并获取最终旋转的矩阵
        angle_deg = np.abs(angle)
        if angle_deg > 90:
            angle_deg = 180 - angle_deg
        delta_angle = angle_deg - 90
        M = cv2.getRotationMatrix2D((center_x, center_y), delta_angle, 1.0)
        # 应用旋转到图像
        dst = cv2.warpAffine(dst, M, (cols, rows))
        # 显示旋转后的图像
        cv2.imshow("dst", dst)
        cv2.waitKey()

        ############################     四点校正         ##############################
        # 获取围绕椭圆的边界框的四个角点
        rect = cv2.boxPoints(ellipse)
        rect = np.int0(rect)
        # 使用指定的比例扩大边界框
        enlarge_ratio = 1.1
        rect_center = rect.sum(axis=0) / 4
        rect_enlarge = rect_center + enlarge_ratio * (rect - rect_center)
        s = rect_enlarge.sum(axis=1)
        pts = rect_enlarge[np.argmin(s)]
        pe = rect_enlarge[np.argmax(s)]
        diff = np.diff(rect_enlarge, axis=1)
        pb = rect_enlarge[np.argmin(diff)]
        pd = rect_enlarge[np.argmax(diff)]
        # 定义透视变换的源点和目标点
        src = np.array([pts, pb, pe, pd], dtype=np.float32)
        dst = np.array([[0, 0], [400, 0], [400, 400], [0, 400]], dtype=np.float32)
        # 计算透视变换矩阵
        M = cv2.getPerspectiveTransform(src, dst)
        # 应用透视变换到图像
        dst = cv2.warpPerspective(img, M, (400, 400))
        # 显示变换后的图像
        cv2.imshow("transformed", dst)
        cv2.waitKey()

        #######################           旋转正视于（原图视角）        ####################################
        # 反转最后的旋转以将变换后的图像恢复到原始方向
        M = cv2.getRotationMatrix2D((dst.shape[1] / 2, dst.shape[0] / 2), -delta_angle, 1.0)
        dst = cv2.warpAffine(dst, M, (dst.shape[1], dst.shape[0]))
        # 显示反转后的图像
        cv2.imshow("reversed", dst)
        processed_img_path = os.path.join(result_folder, img_filename)
        cv2.imwrite(processed_img_path, dst)
        cv2.waitKey()

print("Processing and saving complete.")
