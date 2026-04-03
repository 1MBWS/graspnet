import rospy
import tf
import geometry_msgs.msg
import numpy as np

def send_transform(xyzrpy):
    rospy.init_node('tf_broadcaster')
    br = tf.TransformBroadcaster()
    rate = rospy.Rate(10) # 发布消息的频率

    while not rospy.is_shutdown():
        br.sendTransform(
            (xyzrpy[0], xyzrpy[1], xyzrpy[2]), # 平移
            tf.transformations.quaternion_from_euler(xyzrpy[3], xyzrpy[4], xyzrpy[5]), # 旋转
            rospy.Time.now(),
            'world', # target frame
            'base' # fixed frame
            )
        rate.sleep()
if __name__ == '__main__':
    xyzrpy = [0.4, 0, 0.4, -np.pi, 0, 0]
    print(xyzrpy)
 # 替换为您的 xyzrpy 数据
    send_transform(xyzrpy)
    print("ok")


