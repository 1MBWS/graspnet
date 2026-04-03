import cv2
import numpy as np

# 创建一个全黑的图像
image = np.zeros((720, 1280), dtype=np.uint8)

# 设置矩形区域的值为255（白色）
image[7:309, 326:739] = 255
#image = np.where(image==255, True, False)
# 保存图像为png格式
cv2.imwrite('output.png', image)
