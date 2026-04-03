#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import transforms3d as tfs
import math
import os
import sys
import numpy as np
import open3d as o3d
import time
import argparse
import importlib
import scipy.io as scio
from PIL import Image
import rospy
from geometry_msgs.msg import PoseStamped, Pose
import torch
from graspnetAPI import GraspGroup
from std_msgs.msg import String
from sensor_msgs.msg import Image as Image2
from cv_bridge import CvBridge,CvBridgeError
import cv2
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT_DIR, 'models'))
sys.path.append(os.path.join(ROOT_DIR, 'dataset'))
sys.path.append(os.path.join(ROOT_DIR, 'utils'))

from graspnet import GraspNet, pred_decode
from graspnet_dataset import GraspNetDataset
from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo, create_point_cloud_from_depth_image

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint_path',default="logs/log_kn/checkpoint.tar", help='Model checkpoint path')
parser.add_argument('--num_point', type=int, default=20000, help='Point Number [default: 20000]')
parser.add_argument('--num_view', type=int, default=300, help='View Number [default: 300]')
parser.add_argument('--collision_thresh', type=float, default=0.01, help='Collision Threshold in collision detection [default: 0.01]')
parser.add_argument('--voxel_size', type=float, default=0.01, help='Voxel Size to process point clouds before collision detection [default: 0.01]')
cfgs = parser.parse_args()
def depthcallback(data):
	global pzflag
	if pzflag:
		bridge = CvBridge()
		cv_image = bridge.imgmsg_to_cv2(data,"16UC1")
		cv2.imwrite('/home/j/graspnet-baseline/doc/23/depth.png', cv_image)
		time.sleep(0.1)


def rgbcallback(data):
	global pzflag
	if pzflag:
		bridge = CvBridge()
		cv_image = bridge.imgmsg_to_cv2(data,"bgr8")
		cv2.imwrite('/home/j/graspnet-baseline/doc/23/color.png', cv_image)
		time.sleep(0.1)


class ViewerWithCallback:
    vis = o3d.visualization.VisualizerWithKeyCallback()

    def __init__(self):
        self.flag_exit = False

        self.sensor = o3d.io.AzureKinectSensor(o3d.io.AzureKinectSensorConfig())
        if not self.sensor.connect(0):
            raise RuntimeError('Failed to connect to sensor')

    def escape_callback(self, vis):
        self.flag_exit = True
        return False

    def run(self):
        


        vis_geometry_added = False
        i=0
        while i<=3:
            rgbd = self.sensor.capture_frame(True)
            if rgbd is None:
                continue



            color_filename = '/home/j/graspnet-baseline/doc/d1/color.png'
            print('Writing to {}'.format(color_filename))
            o3d.io.write_image(color_filename, rgbd.color)

            depth_filename = '/home/j/graspnet-baseline/doc/d1/depth.png'
            print('Writing to {}'.format(depth_filename))
            o3d.io.write_image(depth_filename, rgbd.depth)
            
            i=i+1

def get_net():
    # Init the model
    net = GraspNet(input_feature_dim=0, num_view=cfgs.num_view, num_angle=12, num_depth=4,
            cylinder_radius=0.05, hmin=-0.02, hmax_list=[0.01,0.02,0.03,0.04], is_training=False)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net.to(device)
    # Load checkpoint
    checkpoint = torch.load(cfgs.checkpoint_path)
    net.load_state_dict(checkpoint['model_state_dict'])
    start_epoch = checkpoint['epoch']
    print("-> loaded checkpoint %s (epoch: %d)"%(cfgs.checkpoint_path, start_epoch))
    # set model to eval mode
    net.eval()
    return net

def get_and_process_data(data_dir):
    # load data
    color = np.array(Image.open(os.path.join(data_dir, 'color.png')), dtype=np.float32) / 255.0
    depth = np.array(Image.open(os.path.join(data_dir, 'depth.png')))
    workspace_mask = np.array(Image.open(os.path.join(data_dir, 'workspace_mask.png')))
    meta = scio.loadmat(os.path.join(data_dir, 'meta.mat'))
    intrinsic = meta['intrinsic_matrix']
    factor_depth = meta['factor_depth']

    # generate cloud
    camera = CameraInfo(1280.0, 720.0, intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2], factor_depth)
    cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)

    # get valid points
    mask = (workspace_mask & (depth > 0))
    cloud_masked = cloud[mask]
    color_masked = color[mask]

    # sample points
    if len(cloud_masked) >= cfgs.num_point:
        idxs = np.random.choice(len(cloud_masked), cfgs.num_point, replace=False)
    else:
        idxs1 = np.arange(len(cloud_masked))
        idxs2 = np.random.choice(len(cloud_masked), cfgs.num_point-len(cloud_masked), replace=True)
        idxs = np.concatenate([idxs1, idxs2], axis=0)
    cloud_sampled = cloud_masked[idxs]
    color_sampled = color_masked[idxs]

    # convert data
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(cloud_masked.astype(np.float32))
    cloud.colors = o3d.utility.Vector3dVector(color_masked.astype(np.float32))
    end_points = dict()
    cloud_sampled = torch.from_numpy(cloud_sampled[np.newaxis].astype(np.float32))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cloud_sampled = cloud_sampled.to(device)
    end_points['point_clouds'] = cloud_sampled
    end_points['cloud_colors'] = color_sampled

    return end_points, cloud

def get_grasps(net, end_points):
    # Forward pass
    with torch.no_grad():
        end_points = net(end_points)
        grasp_preds = pred_decode(end_points)
    gg_array = grasp_preds[0].detach().cpu().numpy()
    gg = GraspGroup(gg_array)
    return gg

def collision_detection(gg, cloud):
    mfcdetector = ModelFreeCollisionDetector(cloud, voxel_size=cfgs.voxel_size)
    collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=cfgs.collision_thresh)
    gg = gg[~collision_mask]
    return gg

def vis_grasps(gg, cloud):
    gg.nms()
    gg.sort_by_score()
    gg = gg[:1]
    grippers = gg.to_open3d_geometry_list()
    o3d.visualization.draw_geometries([cloud, *grippers])

def det(data_dir,net):
    end_points, cloud = get_and_process_data(data_dir)
    gg = get_grasps(net, end_points)
    if cfgs.collision_thresh > 0:
        gg = collision_detection(gg, np.array(cloud.points))
    gg.nms()
    gg.sort_by_score()
    
    #gg = gg[:50]
    gg = gg[:2]
    print(gg[0].score)
    if gg[0].score >=0.5 :
        target_pose = PoseStamped()
        translation=gg[0].translation
        #print(gg[0].rotation_matrix)
        a=tfs.euler.euler2mat(math.radians(0),math.radians(90),math.radians(0))
        rotation_matrix=np.dot(gg[0].rotation_matrix,a)
        quat=tfs.quaternions.mat2quat(rotation_matrix)
        
        target_pose.header.frame_id = "rgb_camera_link"
        target_pose.header.stamp = rospy.Time.now()
        target_pose.pose.position.x=translation[0]
        target_pose.pose.position.y=translation[1]
        target_pose.pose.position.z=translation[2]-0.02
        target_pose.pose.orientation.w=quat[0]
        target_pose.pose.orientation.x=quat[1]
        target_pose.pose.orientation.y=quat[2]
        target_pose.pose.orientation.z=quat[3]
        o3d.visualization.draw_geometries([cloud])
        #vis_grasps(gg, cloud)
        pub.publish(target_pose)
        
    else :
        global planstate
        planstate = True
def statecallback(state):
    print(state)
    global planstate
    print(planstate)
    planstate = True


if __name__=='__main__':
    rospy.init_node('graspnetpose', anonymous=True)
    planstate = True
    pzflag = True
    pub = rospy.Publisher('/graspnet/planpose', PoseStamped, queue_size=10)
    rospy.Subscriber('/graspnet/planstate', String, statecallback)
    rospy.Subscriber('/depth_to_rgb/image_raw', Image2, depthcallback)
    rospy.Subscriber('/rgb/image_raw', Image2, rgbcallback)
    net = get_net()
    #v = ViewerWithCallback()
    while True:
        if planstate:
            #v.run()
            data_dir = 'doc/23'
            pzflag = False
            planstate = False
            det(data_dir,net)
            pzflag = True
            
    
