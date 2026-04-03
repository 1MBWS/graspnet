from scipy.spatial.transform import Rotation as R
import transforms3d as tfs
import numpy as np 

 
def quaternion2rot(quaternion):
    r = R.from_quat(quaternion)
    rot = r.as_matrix()
    return rot
 
result = tfs.quaternions.quat2mat([0.0573444215535305, -0.7466535228086707, 0.6569399623015324, 0.0874643891432295])
print(result)
# quaternion = [0.044198101941198636, 0.7229274198348, -0.6891935079208644, -0.02085142862078154]
# print(quaternion2rot(quaternion))
 
