import numpy as np
from util import *
from math import pi
import cv2

#这句Python代码定义了一个名为__all__的特殊变量，它是一个字符串列表，用于指定在使用from module import *语句导入模块时，应该导入哪些名字。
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

#角度值转换为弧度值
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


#将普通平面图像转换为透视图像的函数，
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



#定义了一个名为ImageTransformer的类
class ImageTransformer(object):

    #获取图片路径，宽高通道数，
    def __init__(self, image_path, shape=None):
        """
            image_path：要旋转的图像的路径
            shape：输入图像的理想形状，对于原始大小为None。
        """
        self.image_path = image_path
        self.image = load_image(image_path, shape)
 
        self.height = self.image.shape[0]
        self.width = self.image.shape[1]
        self.num_channels = self.image.shape[2]  #通道数
        self.focal = 0   #初始值为0，表示还没有进行任何旋转。

    def rotate_along_axis(self, theta=0, phi=0, gamma=0, dx=0, dy=0, dz=0):
        """
            theta：绕x轴的旋转
            phi：绕y轴旋转
            gamma：绕z轴旋转（基本上是2D旋转）
            dx：沿x轴的平移
            dy：沿y轴的平移
            dz：沿z轴的平移（到图像的距离）
        """
        # 用于将角度转换为弧度。X,Y,Z
        rtheta, rphi, rgamma = get_rad(theta, phi, gamma)

        #计算出图像的对角线长度,,绕Z轴旋转为例
        d = np.sqrt(self.height**2 + self.width**2)
        #这句代码的作用是计算出旋转后的图像的理想焦距，以便调整图像的缩放比例。
        #检查 rgamma 是否为 0，如果不是，则返回 2 * np.sin(rgamma)，否则返回 1。
        # 这里将 rgamma 视为绕 z 轴旋转的角度。
        #如果 rgamma 为 0，则直接将焦距设置为 d。这里的焦距表示旋转后的图像到旋转平面的距离。
        self.focal = d / (2 * np.sin(rgamma) if np.sin(rgamma) != 0 else 1)
        dz = self.focal    #将沿z轴的平移距离dz设为focal。

        # 生成了一个3D旋转和平移矩阵
        mat = self.get_M(rtheta, rphi, rgamma, dx, dy, dz)
        #对self.image进行透视变换，以生成新的图像。该方法需要传入两个参数：输入的图像和变换矩阵，以及输出图像的大小。
        return cv2.warpPerspective(self.image.copy(), mat, (self.width, self.height))

    #计算变换矩阵的函数get_M
    #函数首先通过类属性self.width，self.height和self.focal获取图像的宽、高和理想焦距。
    '''theta: 绕X轴旋转的角度，单位为度数
        phi: 绕Y轴旋转的角度，单位为度数
        gamma: 绕Z轴旋转的角度，单位为度数
        dx: 沿X轴的平移距离
        dy: 沿Y轴的平移距离
        dz: 沿Z轴的平移距离'''
    '''该函数计算出一种将三维坐标转换为二维坐标的变换矩阵。
    在该变换中，图像将绕着X，Y，Z轴旋转，并以dx，dy和dz为基础沿着三个轴平移。
    同时，图像会进行透视投影，最后输出变换后的2D图像。'''
    def get_M(self, theta, phi, gamma, dx, dy, dz):
        w = self.width
        h = self.height
        f = self.focal #理想焦距

        # Projection 2D -> 3D matrix
        A1 = np.array([[1, 0, -w/2],
                       [0, 1, -h/2],
                       [0, 0, 1],
                       [0, 0, 1]])

        # Rotation matrices around the X, Y, and Z axis
        RX = np.array([[1, 0, 0, 0],
                       [0, np.cos(theta), -np.sin(theta), 0],
                       [0, np.sin(theta), np.cos(theta), 0],
                       [0, 0, 0, 1]])

        RY = np.array([[np.cos(phi), 0, -np.sin(phi), 0],
                       [0, 1, 0, 0],
                       [np.sin(phi), 0, np.cos(phi), 0],
                       [0, 0, 0, 1]])

        RZ = np.array([[np.cos(gamma), -np.sin(gamma), 0, 0],
                       [np.sin(gamma), np.cos(gamma), 0, 0],
                       [0, 0, 1, 0],
                       [0, 0, 0, 1]])

        # Composed rotation matrix with (RX, RY, RZ)
        R = np.dot(np.dot(RX, RY), RZ)

        # Translation matrix
        T = np.array([[1, 0, 0, dx],
                      [0, 1, 0, dy],
                      [0, 0, 1, dz],
                      [0, 0, 0, 1]])

        # Projection 3D -> 2D matrix
        A2 = np.array([[f, 0, w/2, 0],
                       [0, f, h/2, 0],
                       [0, 0, 1, 0]])
        return np.dot(A2, np.dot(T, np.dot(R, A1)))


if __name__ == '__main__':
    img_dir = "images/36.jpg"
    ImageTr = ImageTransformer(img_dir)
    ang = 35.1
    res = ImageTr.rotate_along_axis(theta=ang, dx=0, dy=0)
    # res = ImageTr.rotate_along_axis(phi=ang, dx=100, dy=100)  # rotate around y axis
    # res = ImageTr.rotate_along_axis(gamma=ang, dx=100, dy=100)  # rotate around z axis
    #show_image("res", res)
    #save_image("images/20-188.jpg".format(str(ang).zfill(3)), crop_roi(res))
    cv2.imwrite("images/0.jpg", res)

    #对称旋转
    img_dir = "images/0.jpg"
    ImageTr = ImageTransformer(img_dir)
    res = ImageTr.rotate_along_axis(theta=-ang, dx=0, dy=0)
    # res = ImageTr.rotate_along_axis(phi=ang, dx=100, dy=100)  # rotate around y axis
    # res = ImageTr.rotate_along_axis(gamma=ang, dx=100, dy=100)  # rotate around z axis
    # show_image("res", res)
    # save_image("images/20-188.jpg".format(str(ang).zfill(3)), crop_roi(res))
    cv2.imwrite("images/777.jpg", res)









  # #000000000000000000000000000000000000000000000000000000000000000
  #
  #   # 加载背景图像和要移动的图像
  #   bg = cv2.imread("bg.jpg")
  #   img = cv2.imread("img.jpg")
  #
  #   # 确定背景和图像大小
  #   bg_h, bg_w, _ = bg.shape
  #   img_h, img_w, _ = img.shape
  #
  #   # 计算放置图像的左上角坐标
  #   x = (bg_w - img_w) // 2
  #   y = (bg_h - img_h) // 2
  #
  #   # 创建新图像并将图像放置在中央
  #   new_img = bg.copy()
  #   new_img[y:y + img_h, x:x + img_w] = img
  #
  #   # 显示或保存新图像
  #   cv2.imshow("result", new_img)
  #   cv2.waitKey(0)
  #   cv2.imwrite("images/result.jpg", new_img)

