import numpy as np
import pyrealsense2 as rs
import time
import cv2
from PIL import Image
import open3d as o3d
import os
import sys
import argparse
import importlib
import scipy.io as scio
import json
import math
from copy import deepcopy

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT_DIR, 'models'))
sys.path.append(os.path.join(ROOT_DIR, 'dataset'))
sys.path.append(os.path.join(ROOT_DIR, 'utils'))
import torch
from graspnetAPI import GraspGroup
from graspnet import GraspNet, pred_decode
from graspnet_dataset import GraspNetDataset
from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo, create_point_cloud_from_depth_image

num_point = 20000
num_view = 300
collision_thresh = 0.01
voxel_size = 0.01
checkpoint_path = './logs/log_rs2/checkpoint.tar'

def get_net():
    # Init the model
    net = GraspNet(input_feature_dim=0, num_view=num_view, num_angle=12, num_depth=4,
                   cylinder_radius=0.05, hmin=-0.02, hmax_list=[0.01, 0.02, 0.03, 0.04], is_training=False)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net.to(device)
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path)
    net.load_state_dict(checkpoint['model_state_dict'])
    start_epoch = checkpoint['epoch']
    print("-> loaded checkpoint %s (epoch: %d)" % (checkpoint_path, start_epoch))
    # set model to eval mode
    net.eval()
    return net

def get_grasps(net, end_points):
    # Forward pass
    # 不计算梯度
    with torch.no_grad():
        end_points = net(end_points)
        grasp_preds = pred_decode(end_points)
    # 返回np.array()
    # gg_array shape(n,17) n是预测的夹抓的个数
    gg_array = grasp_preds[0].detach().cpu().numpy()
    gg = GraspGroup(gg_array)
    return gg

def collision_detection(gg, cloud):
    mfcdetector = ModelFreeCollisionDetector(cloud, voxel_size=voxel_size)
    collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=collision_thresh)
    gg = gg[~collision_mask]
    return gg

import rospy
from ur_planning.srv import grasp_pose

def send_joint_configuration(xyzrpy_list):
    rospy.init_node('pose_client')
    rospy.wait_for_service('pose_service')
    try:
       pose_service = rospy.ServiceProxy('pose_service', grasp_pose)
       response = pose_service(*xyzrpy_list)
       rospy.loginfo("Received response: %s", response.result)
    except rospy.ServiceException as e:
       rospy.logerr("Service call failed: %s", str(e))


'''
       request = SetBoolRequest()
       request.data = True 
       response = pose_service(request)
       if response.success:
          print('Joint configuration set successfully.')
       else:
          print('Failed to set joint configuration.')

    except rospy.ServiceException as e:
       print('Service call failed:', str(e))

'''

def R2rpy(R):
    # assert (isRotationMatrix(R))
        sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
        singular = sy < 1e-6
        if not singular:
            x = math.atan2(R[2, 1], R[2, 2])
            y = math.atan2(-R[2, 0], sy)
            z = math.atan2(R[1, 0], R[0, 0])
        else:
            x = math.atan2(-R[1, 2], R[1, 1])
            y = math.atan2(-R[2, 0], sy)
            z = 0
        return np.array([x, y, z])

def main():
    # 配置相机输入
    align = rs.align(rs.stream.color)
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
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
    # factor_depth = pipeline.get_device().first_depth_sensor().get_depth_scale()
    factor_depth = 1000
    ##这里需要改变
    workspace_mask = np.array(Image.open('/home/g/graspnet-baseline22/workspace_mask.png'))
    workspace_mask = np.where(workspace_mask==255, True, False)
    # 加载网络
    print("开始加载网络")
    net = get_net()
    print("网路加载完毕")
    i=0
    # 定义点云类
    pointcloud = o3d.geometry.PointCloud()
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
        color_img_yolo = np.array(color_frame.get_data(), dtype=np.float32) 
        color_img = np.array(color_frame.get_data(), dtype=np.float32) / 255.0
        depth_img = np.array(depth_frame.get_data())
        if i==0:
            bgr_img = cv2.cvtColor(color_img_yolo, cv2.COLOR_BGR2RGB)
            cv2.imwrite('/home/g/graspnet-baseline22/bgr_img.png',bgr_img)
            i = i + 1
        # color = o3d.geometry.Image(color_img)
        # depth = o3d.geometry.Image(depth_img)
        camera = CameraInfo(1280.0, 720.0, intrinsic.fx, intrinsic.fy, intrinsic.ppx, intrinsic.ppy, factor_depth)
        # 生成点云
        cloud = create_point_cloud_from_depth_image(depth_img, camera, organized=True)
        print(color_img)
        # 得到有用的三维点
        mask = (workspace_mask & (depth_img > 0))
        cloud_masked = cloud[mask]
        color_masked = color_img[mask]
        # 下采样
        if len(cloud_masked) >= num_point:
            print("在len(cloud_masked) >= num_point的条件下")
            idxs = np.random.choice(len(cloud_masked), num_point, replace=False)
        else:
            print("在len(cloud_masked) < num_point的条件下")
            idxs1 = np.arange(len(cloud_masked))
            idxs2 = np.random.choice(len(cloud_masked), num_point - len(cloud_masked), replace=True)
            idxs = np.concatenate([idxs1, idxs2], axis=0)
        cloud_sampled = cloud_masked[idxs]
        color_sampled = color_masked[idxs]

        # cloud用于open3d可视化, cloud.points用于碰撞检测
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(cloud_masked.astype(np.float32))
        cloud.colors = o3d.utility.Vector3dVector(color_masked.astype(np.float32))
        # end_points为最后进行inference的点云
        end_points = dict()
        # cloud_sampled增加一维，转换为张量
        cloud_sampled = torch.from_numpy(cloud_sampled[np.newaxis].astype(np.float32))
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        cloud_sampled = cloud_sampled.to(device)
        # 生成最终的三维点
        end_points['point_clouds'] = cloud_sampled
        end_points['cloud_colors'] = color_sampled
        # inference grasps
        pred = get_grasps(net, end_points)
        # 碰撞检测
        if collision_thresh > 0:
            pred = collision_detection(pred, np.array(cloud.points))
        pred = pred.nms()
        # 按照score给grasp排序，与raw_label不同，此处score数值越大越好
        pred.sort_by_score()
        if len(pred)>50:
            pred = pred[:50]
        pred.sort_by_score()
        
        
        '''
        for i in range(len(pred)-1,-1,-1):
            if pred[i].translation[0]< point_left_up[0]+0.02 or pred[i].translation[0] >point_right_bottom[0]-0.02\
                      or pred[i].translation[1]<point_left_up[1]+0.02 or pred[i].translation[1]>point_right_bottom[1]-0.02:
                pred.remove(i)
        '''
        vis_pred = deepcopy(pred)
        vis_pred = vis_pred[:1]
        grippers = vis_pred.to_open3d_geometry_list()

        o3d.visualization.draw_geometries([cloud, *grippers])
        
        #fields=str(pred).split(",")
        #print(fields)
        #translation=None
        #for field in fields:
            #if "translation:" in field:
                #translation_field = field.split("[")[1].split("]")[0]
                #translation_values = translation_field.split()
                #translation = [float(value) for value in translation_values]
        #print(translation)
        ##这里需要改变
        cam2robot = np.loadtxt('real/camera_pose.txt', delimiter=' ')
        R_grasp2camera, t_grasp2camera = pred[0].rotation_matrix, pred[0].translation
        rot_y_0point5pi = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        t_grasp2camera.shape = (1, 3)
        grasp2camera = np.concatenate(
            (np.concatenate((R_grasp2camera, t_grasp2camera.T), axis=1), np.array([[0, 0, 0, 1]])), axis=0)
        # print(f"primitive grasp2camera:{ur_robot.R2rpy(R_grasp2camera)*57.3}")
        grasp2robot = np.dot(cam2robot, grasp2camera)

        t_grasp2robot = grasp2robot[0:3, 3]
        R_grasp2robot = grasp2robot[0:3, 0:3]
        R_grasp2robot = np.dot(R_grasp2robot, rot_y_0point5pi)
        rpy_grasp2robot = R2rpy(R_grasp2robot)
        print(f"t_grasp2robot:{t_grasp2robot}")
        print(f"rpy_grasp2robot:{rpy_grasp2robot * 57.3}")
        width = pred[0].width * 10 + 0.05
        if width > 0.85:
            width = 0.85
        elif width < 0.4:
            width = 0.4
        # real grasp
        t_grasp2robot = t_grasp2robot.tolist()
        rpy_grasp2robot = rpy_grasp2robot.tolist()
        xyzrpy_list = t_grasp2robot+rpy_grasp2robot
        print(xyzrpy_list)
        
        # send_joint_configuration(xyzrpy_list)
        # 创建点云可视化窗口
        #vis = o3d.visualization.VisualizerWithKeyCallback()
        #vis.create_window("PointCloud_result", 1280, 720)
        #geometrie_added = False
        ## 点云可视化
        #grippers = pred.to_open3d_geometry_list()
        ##o3d.visualization.draw_geometries([cloud,*grippers])
        #pointcloud.clear()
        #pointcloud += cloud
        #for pcd in grippers:
            ##mesh_point_cloud = o3d.geometry.PointCloud()
            #mesh_point_cloud = pcd.sample_points_poisson_disk(20000)
            #pointcloud += mesh_point_cloud
            ##pointcloud += pcd
        #if not geometrie_added:
            #vis.add_geometry(pointcloud)
            #geometrie_added = True
        #print('aaaaa')
        #vis.update_geometry(pointcloud)
        #print('bbbbb')
        #vis.poll_events()
        #print('ccccc')
        #vis.update_renderer()
        #print('ddddd')
        #vis.run()
        #vis.destroy_window()
        print('即将发送点位')
        send_joint_configuration(xyzrpy_list)
    #vis.destroy_window()

if __name__ == '__main__':
    main()
