import cv2 as cv
import numpy as np

# 读取图像
image = cv.imread('90.jpg', cv.IMREAD_COLOR)  # 使用彩色图像以显示红色线条

# 生成椭圆结构元素
es = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 4))

# 背景帧
background = None

# 得到链码
def chain_code(cnt):
    diff_cnt = np.diff(cnt, axis=0)
    a = diff_cnt.tolist()
    for i in a:
        for j in range(0, 2):
            if i[j] > 0:
                i[j] = 1
            elif i[j] < 0:
                i[j] = -1
    dic = {(1, 0): 0, (1, 1): 1, (0, 1): 2, (-1, 1): 3, (-1, 0): 4, (-1, -1): 5, (0, -1): 6, (1, -1): 7}
    direction = [tuple(x) for x in a]
    code = list(map(dic.get, direction))
    code = np.array(code)
    return code

# 对图像进行处理
gray_image = cv.GaussianBlur(image, (21, 21), 0)
gray_image = cv.threshold(gray_image, 127, 255, cv.THRESH_BINARY)[1]
gray_image = cv.cvtColor(gray_image, cv.COLOR_BGR2GRAY)  # 将图像转换为CV_8UC1格式
contours, _ = cv.findContours(gray_image, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

for c in contours:
    cnt = np.squeeze(c)
    cnt = np.insert(cnt, 0, cnt[-1], axis=0)
    if len(cnt) > 20:
        freeman_code = chain_code(cnt)
        print("链码的长度为{}".format(len(freeman_code)))
        print(freeman_code)

        # 绘制链码的形状为红色线条
        for i in range(1, len(cnt)):
            cv.line(image, (cnt[i - 1][0], cnt[i - 1][1]), (cnt[i][0], cnt[i][1]), (0, 0, 255), 2)

# 保存生成的图像
cv.imwrite('output_image.png', image)

# 显示图像和轮廓
cv.namedWindow('image', cv.WINDOW_NORMAL)
cv.resizeWindow('image', 800, 600)
cv.imshow('image', image)
cv.waitKey(0)
cv.destroyAllWindows()
