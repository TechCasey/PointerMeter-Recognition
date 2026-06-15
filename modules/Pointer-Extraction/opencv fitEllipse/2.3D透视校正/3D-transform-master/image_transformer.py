import cv2
import numpy as np
from math import pi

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
        self.image_path = image_path
        self.image = load_image(image_path, shape)
        self.height = self.image.shape[0]
        self.width = self.image.shape[1]
        self.num_channels = self.image.shape[2]  #通道数
        self.focal = 0   #初始值为0，表示还没有进行任何旋转。
    def rotate_along_axis(self, theta=0, phi=0, gamma=0, dx=0, dy=0, dz=0):
        # 用于将角度转换为弧度。X,Y,Z
        rtheta, rphi, rgamma = get_rad(theta, phi, gamma)
        #计算出图像的对角线长度,,绕Z轴旋转为例
        d = np.sqrt(self.height**2 + self.width**2)
        self.focal = d / (2 * np.sin(rgamma) if np.sin(rgamma) != 0 else 1)
        dz = self.focal    #将沿z轴的平移距离dz设为focal。
        # 生成了一个3D旋转和平移矩阵
        mat = self.get_M(rtheta, rphi, rgamma, dx, dy, dz)
        #对self.image进行透视变换，以生成新的图像。该方法需要传入两个参数：输入的图像和变换矩阵，以及输出图像的大小。
        return cv2.warpPerspective(self.image.copy(), mat, (self.width, self.height))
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
    img_dir = "141.jpg"
    ImageTr = ImageTransformer(img_dir)
    ang = 60
    #res = ImageTr.rotate_along_axis(theta=ang, dx=0, dy=0)  # rotate around x axis
    res = ImageTr.rotate_along_axis(phi=ang, dx=0, dy=0)  # rotate around y axis
    # res = ImageTr.rotate_along_axis(gamma=ang, dx=100, dy=100)  # rotate around z axis
    cv2.imwrite("1411.jpg", res)


