import cv2 as cv
from function import rec ########自定义库
import time

if __name__ == '__main__':

    rec().searchmax() #检测出量程范围
    sum = 0
    for num in range(1, 8):##############输入图片索引！！！！！！！！！！
                data = 0.625

                global time_start
                time_start = time.time()

                file = './your_dataset/' + str(num) + '.jpg'
                img = cv.imread(file)
                img = cv.resize(img, (390, 390)) #train2 390 390 train3 370 370 train1 320 320
                rec().searchnow(img)

                if (img is not None) :
                    imggray = rec().gray(img)
                    # imggray = rec().bilateralfliter(imggray)
                    imgbinary = rec().binary(imggray)

                    imgc = rec().searchcircle(img, imggray)
                    rec().maxrange()
                    if(imgc is not None):

                        test = rec().searchoutline(imgc, imgc)
                        # cv.imwrite('imgoutline.jpg', test)
                        imgcl = rec().searchlinepro(imgc, test)
                        # cv.imwrite('imgline.jpg', imgcl)
                        if(imgcl is not None):
                            # print('good')
                            ret = rec().calculation(num)
                            # rec().loss(data)
                            cv.imshow('main' + str(num), imgcl)
                            sum = sum+1
                            # cv.imwrite('exmtrain3.jpg', imgcl)
                        # cv.waitKey()
                        else:
                            print('error:' + str(num) + ' false no line')
                            # cv.waitKey()
                    else:
                        print('error:' + str(num) + ' false no circle')
                        errorcirlce = errorcirlce + 1
                else:
                    print('read file error')
                global time_end
                time_end = time.time()
                time_sum = time_end - time_start
    cv.waitKey()

