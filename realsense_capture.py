import numpy as np
import pyrealsense2 as rs
import cv2
import time
import json
import os

# 鼠标回调函数
def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print("Pixel coordinates at (x, y) = ({}, {})".format(x, y))

def main():
    print('111')
    mask_img = cv2.imread('/home/g/graspnet-baseline22/workspace_mask.png')
    # 配置相机输入
    align = rs.align(rs.stream.color)
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    pipe = rs.pipeline()
    # 配置
    pipeline = pipe.start(cfg)
    # 获取相机参数
    intrinsic = pipeline.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    camera_parameters = {'fx': intrinsic.fx, 'fy': intrinsic.fy,
                         'ppx': intrinsic.ppx, 'ppy': intrinsic.ppy,
                         'height': intrinsic.height, 'width': intrinsic.width,
                         'depth_scale': pipeline.get_device().first_depth_sensor().get_depth_scale()
                         }

    with open('./result/intrinsics.json', 'w') as fp:
        json.dump(camera_parameters, fp)
    # 开始时间
    T_start = time.time()
    while True:
        # 获取图片
        frameset = pipe.wait_for_frames()
        # 对齐
        aligned_frames = align.process(frameset)

        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        # 放掉前面几帧
        if time.time() - T_start < 3:
            continue
        # 将彩色图像数据转换为浮点数类型的NumPy数组，并将像素值归一化到0到1之间。
        color_img = np.array(color_frame.get_data(), dtype=np.float32) 
        depth_img = np.array(depth_frame.get_data())
        cv2.imshow('color_img',color_img)
        
        keyword = cv2.waitKey(1)
        if keyword == ord('s'):      # 按s保存当前图片
            file_count = len(os.listdir('/home/g/graspnet-baseline22/picture/'))
            new_file_name = f'/home/g/graspnet-baseline22/picture/{file_count + 1}.png'
            cv2.imwrite(new_file_name, color_img)
        elif keyword == ord('q'):     # 按q退出
            break


cv2.namedWindow('color_img')
cv2.setMouseCallback('color_img', mouse_callback)
main()


