# Ros
import rospy
import tf
from tf.transformations import *

# Utility
import numpy as np

# msg & convert
from cv_bridge import CvBridge, CvBridgeError
from std_msgs.msg import Int32MultiArray,MultiArrayLayout,MultiArrayDimension
from geometry_msgs.msg import Pose
from sensor_msgs.msg import Image,CompressedImage
from sensor_msgs.msg import PointCloud2, PointField
import sensor_msgs.point_cloud2 as pc2
from ctypes import * # convert float to uint32

# 3D
import open3d as o3d
import cv2

# The data structure of each point in ros PointCloud2: 16 bits = x + y + z + rgb
FIELDS_XYZ = [
    PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
]
FIELDS_XYZRGB = FIELDS_XYZ + \
    [PointField(name='rgb', offset=12, datatype=PointField.UINT32, count=1)]

# Bit operations
BIT_MOVE_16 = 2**16
BIT_MOVE_8 = 2**8
convert_rgbUint32_to_tuple = lambda rgb_uint32: (
    (rgb_uint32 & 0x00ff0000)>>16, (rgb_uint32 & 0x0000ff00)>>8, (rgb_uint32 & 0x000000ff)
)
convert_rgbFloat_to_tuple = lambda rgb_float: convert_rgbUint32_to_tuple(
    int(cast(pointer(c_float(rgb_float)), POINTER(c_uint32)).contents.value)
)

# class


class Ros_cam:
    def __init__(self, cam_name, rgb_topic = None, dep_topic = None, camMatrix = [],camDistort = [], dep_image_scale = 1000, depth_trunc = 5,rgb_rotate = False,dep_rotate = False,sub_regis_tag = True):
        
        rospy.loginfo(f":: Starting {cam_name} class::")
        self.rgb_topic = rgb_topic
        self.dep_topic = dep_topic
        self.dep_image_scale = dep_image_scale
        self.depth_trunc = depth_trunc
        
        self.rgb_rotate = rgb_rotate
        self.dep_rotate = dep_rotate

        if rgb_topic is not None:
            self.rgb_cls = Image_compress_class(rgb_topic,sub_regis_tag = sub_regis_tag)

        if dep_topic is not None:
            self.depth_cls = Image_raw_class(dep_topic,img_type="depth",sub_regis_tag = sub_regis_tag)

        self.camMatrix = camMatrix
        self.camDistort = camDistort

    def stop_receive(self):
        if self.rgb_topic is not None:
            self.rgb_cls.stop_receive()

        if self.dep_topic is not None:
            self.depth_cls.stop_receive()
    
    def start_receive(self):
        if self.rgb_topic is not None:
            self.rgb_cls.start_receive()

        if self.dep_topic is not None:
            self.depth_cls.start_receive()

    def get_rgb(self):
        if self.rgb_topic is not None :

            rgb_img = self.rgb_cls.get_CvImage()
            
            if self.rgb_rotate:
                rgb_img = cv2.rotate(rgb_img,cv2.ROTATE_180)
            return rgb_img
        else:
            return None

    def get_depth(self):
        if self.dep_topic is not None :

            dep_img = self.depth_cls.get_CvImage()
            if self.dep_rotate:
                dep_img = cv2.rotate(dep_img,cv2.ROTATE_180)
            return dep_img
        else:
            return None
        
    def get_rgbd(self):
        if self.rgb_topic is not None and self.dep_topic is not None:

            rgb_img = self.rgb_cls.get_CvImage()
            dep_img = self.depth_cls.get_CvImage()

            if self.rgb_rotate:
                rgb_img = cv2.rotate(rgb_img,cv2.ROTATE_180)
                dep_img = cv2.rotate(dep_img,cv2.ROTATE_180)

            return rgb_img, dep_img
        else:
            return None
        
    def buildPCD(self, rgb_image = None, depth_image = None, camMatrix = None):

        only_depth = False

        if rgb_image is None:
            if self.rgb_topic is not None:
                rgb_image = self.rgb_cls.get_CvImage()
                if rgb_image is None:
                    return None  # rgb expected but not available yet
            else:
                only_depth = True

        if depth_image is None:
            depth_image = self.depth_cls.get_CvImage()

        if depth_image is None:
            return None

        # color and depth must share resolution for create_from_color_and_depth
        if (not only_depth) and rgb_image.shape[:2] != depth_image.shape[:2]:
            rospy.logwarn(f"buildPCD: color {rgb_image.shape[:2]} != depth {depth_image.shape[:2]}; returning None")
            return None

        # Open3D reads the raw image buffer ignoring numpy strides, so a rotated /
        # cropped / flipped view must be made C-contiguous first or it reads garbage.
        depth_image = np.ascontiguousarray(depth_image)

        K = self.camMatrix if camMatrix is None else np.asarray(camMatrix)

        # PinholeCameraIntrinsic expects (width, height, fx, fy, cx, cy)
        h, w = depth_image.shape[:2]
        depth = o3d.geometry.Image(depth_image)
        self.cam_intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h,
                                                           K[0,0], K[1,1],
                                                           K[0,2], K[1,2])

        if only_depth:
            pcd = o3d.geometry.PointCloud.create_from_depth_image(depth,self.cam_intrinsic,depth_scale=self.dep_image_scale, depth_trunc=self.depth_trunc)
        else:
            color = o3d.geometry.Image(np.ascontiguousarray(cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)))
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(color, depth, depth_scale=self.dep_image_scale, depth_trunc=self.depth_trunc, convert_rgb_to_intensity=False)
            pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self.cam_intrinsic)

        return pcd

class Image_compress_class : 
    def __init__(self,topic,sub_regis_tag = True) :
        self.topic = topic
        self.br = CvBridge()
        # rospy.loginfo(":: Compress Image Received Msg ::")
        self.sub_regis_tag = sub_regis_tag
        if self.sub_regis_tag:
            self.compressed_image_sub = rospy.Subscriber(topic,CompressedImage,self.compressed_image_callback)

        self.received_msg = None 
        self.blank_img = np.zeros((480,640,3), np.uint8)

    def stop_receive(self):
        if self.sub_regis_tag:
            self.sub_regis_tag = False
            self.compressed_image_sub.unregister()
            
    def start_receive(self):
        if not self.sub_regis_tag:
            self.sub_regis_tag = True
            self.compressed_image_sub = rospy.Subscriber(self.topic,CompressedImage,self.compressed_image_callback)

    def compressed_image_callback(self,msg) : 
        self.received_msg = msg

    def get_CvImage(self) : 
        if self.sub_regis_tag:
            if self.received_msg is not None : 
                try : 
                    image = self.br.compressed_imgmsg_to_cv2(self.received_msg,"bgr8")
                    return image
                
                except CvBridgeError as e : 
                    rospy.logerr(e)
                    return None
                
            else : 
                return None
        else:
            try:
                msg = rospy.wait_for_message(self.topic, CompressedImage, timeout=1.0)
                image = self.br.compressed_imgmsg_to_cv2(msg,"bgr8")
                return image

            except rospy.ROSException as e:
                rospy.logwarn("No image received within the timeout period.")
                return None

        
    def convertCvToRosMsg(self,img) : 
        try : 
            # img = cv2.imencode('.png',img)
            image = self.br.cv2_to_compressed_imgmsg(img,"jpg")
            return image
        
        except CvBridgeError as e :
            rospy.logerr(e) 
            return None 

class Image_raw_class : 
    def __init__(self,topic,img_type = "rgb",sub_regis_tag = True) :
        self.topic = topic
        self.br = CvBridge()
        self.sub_regis_tag = sub_regis_tag
        if self.sub_regis_tag:
            self.raw_image_sub = rospy.Subscriber(topic,Image,self.raw_image_callback)

        self.received_msg = None 
        self.img_type = img_type
    
    def stop_receive(self):
        if self.sub_regis_tag:
            self.raw_image_sub.unregister()
            self.sub_regis_tag = False
            
    def start_receive(self):
        if not self.sub_regis_tag:
            self.raw_image_sub = rospy.Subscriber(self.topic,Image,self.raw_image_callback)
            self.sub_regis_tag = True

    def raw_image_callback(self,msg) : 
        self.received_msg = msg

    def get_CvImage(self) : 
        if self.sub_regis_tag:
            if self.received_msg is not None : 
                try : 
                    if self.img_type == "rgb":
                        image = self.br.imgmsg_to_cv2(self.received_msg,"bgr8")
                    else:
                        image = self.br.imgmsg_to_cv2(self.received_msg,"32FC1")
                        image = image.astype(np.float32)
                    return image
                
                except CvBridgeError as e : 
                    rospy.logerr(e)
                    return None 
                
            else : 
                return None 
        else:
            try:
                msg = rospy.wait_for_message(self.topic, Image, timeout=1.0)
                if self.img_type == "rgb":
                    image = self.br.imgmsg_to_cv2(msg,"bgr8")
                else:
                    image = self.br.imgmsg_to_cv2(msg,"32FC1")
                    image = image.astype(np.float32)
                return image

            except rospy.ROSException as e:
                rospy.logwarn("No image received within the timeout period.")
                return None
        
    def convertCvToRosMsg(self,img) : 
        try : 
            # img = cv2.imencode('.png',img)
            image = self.br.cv2_to_imgmsg(img, "bgr8")
            return image
        
        except CvBridgeError as e :
            rospy.logerr(e) 
            return None 
        

# func
def convertCloudFromRosToOpen3d(received_ros_cloud):
    # print(":: convertCloudFromRosToOpen3d ::")
    open3d_cloud = o3d.geometry.PointCloud()
    if received_ros_cloud is not None:
        # Get cloud data from ros_cloud

        field_names=[field.name for field in received_ros_cloud.fields]
        cloud_data = list(pc2.read_points(received_ros_cloud, skip_nans=True, field_names = field_names))

        print(f"field_names : {field_names}")
        # Check empty
        
        if len(cloud_data)==0:
            print("Converting an empty cloud")
            return None  

        # Set open3d_cloud
        # print("field_names : ",field_names)
        if "rgb" in field_names:
            IDX_RGB_IN_FIELD=3 # x, y, z, rgb
            
            # Get xyz
            xyz = [(x,y,z) for x,y,z,rgb in cloud_data ] # (why cannot put this line below rgb?)

            # Get rgb
            # Check whether int or float
            if type(cloud_data[0][IDX_RGB_IN_FIELD])==float: # if float (from pcl::toROSMsg)
                rgb = [convert_rgbFloat_to_tuple(rgb) for x,y,z,rgb in cloud_data ]
            else:
                rgb = [convert_rgbUint32_to_tuple(rgb) for x,y,z,rgb in cloud_data ]

            # combine
            open3d_cloud.points = o3d.utility.Vector3dVector(np.array(xyz))
            open3d_cloud.colors = o3d.utility.Vector3dVector(np.array(rgb)/255.0)
        elif "r" in field_names and "g" in field_names and "b" in field_names:
            IDX_RGB_IN_FIELD=3 # x, y, z, r, g, b
            
            cloud_data = np.array(cloud_data)
 
            open3d_cloud.points = o3d.utility.Vector3dVector(cloud_data[:,:3])
            open3d_cloud.colors = o3d.utility.Vector3dVector(cloud_data[:,3:])

        elif "intensity" in field_names:
            xyz = [(x,y,z) for x,y,z,intensity in cloud_data ] # get xyz
            open3d_cloud.points = o3d.utility.Vector3dVector(np.array(xyz))
        else:
            xyz = [(x,y,z) for x,y,z in cloud_data ] # get xyz
            open3d_cloud.points = o3d.utility.Vector3dVector(np.array(xyz))

        # return
        print("open3d_cloud : ",open3d_cloud)
        return open3d_cloud
    else:
        return None

def convertCloudFromOpen3dToRos(point_cloud,link = "base_link"):
    # Convert Open3D PointCloud to numpy array
    points = np.asarray(point_cloud.points)
    if point_cloud.has_colors():
        colors = np.asarray(point_cloud.colors)
    else:
        colors = np.full(np.asarray(point_cloud.points).shape,1)
    # Create ROS PointCloud2 message
    ros_msg = PointCloud2()
    ros_msg.header.stamp = rospy.Time.now()
    ros_msg.header.frame_id = link
    ros_msg.height = 1
    ros_msg.width = len(points)
    ros_msg.fields.append(PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1))
    ros_msg.fields.append(PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1))
    ros_msg.fields.append(PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1))
    ros_msg.fields.append(PointField(name="r", offset=12, datatype=PointField.FLOAT32, count=1))
    ros_msg.fields.append(PointField(name="g", offset=16, datatype=PointField.FLOAT32, count=1))
    ros_msg.fields.append(PointField(name="b", offset=20, datatype=PointField.FLOAT32, count=1))
    ros_msg.is_bigendian = False
    ros_msg.point_step = 24
    ros_msg.row_step = ros_msg.point_step * len(points)
    ros_msg.is_dense = True
    # Convert numpy arrays to binary data and add to ROS message
    ros_msg.data = np.hstack((points, colors)).astype(np.float32).tostring()
    return ros_msg


def get_transform_tf(source_frame,target_frame) : 
    now = rospy.Time(0)
    tf_listener = tf.TransformListener()

    try : 
        tf_listener.waitForTransform(source_frame,target_frame,now,rospy.Duration(0.5))
        (trans ,rot) = tf_listener.lookupTransform(source_frame,target_frame,now)
        R = quaternion_matrix(rot)

        return np.array([[R[0,0],R[0,1],R[0,2],trans[0]],
                            [R[1,0],R[1,1],R[1,2],trans[1]],
                            [R[2,0],R[2,1],R[2,2],trans[2]],
                            [0.    ,0.    ,0.    ,1.      ]])
    
    except Exception as e: 
        print(f"get_transform_tf : {e}")
        return None
    
def YolotoRosInt32MultiArray(xyxy, contours, conf, cls):
    data_array = Int32MultiArray()
    layout = MultiArrayLayout()

    xyxy_num = len(xyxy)
    flat_xyxy = np.array(xyxy).reshape(-1).tolist()
    dim_xyxy = MultiArrayDimension()
    dim_xyxy.label = "xyxy"
    dim_xyxy.size = xyxy_num
    dim_xyxy.stride = xyxy_num*4

    layout.dim.append(dim_xyxy)
    data_array.data += flat_xyxy

    conf_num = len(conf)
    conf = np.array(conf).reshape(-1)*1000
    flat_conf = conf.astype(np.int32).tolist()
    dim_conf = MultiArrayDimension()
    dim_conf.label = "confidence"
    dim_conf.size = conf_num
    dim_conf.stride = conf_num*1

    layout.dim.append(dim_conf)
    data_array.data += flat_conf

    cls_num = len(cls)
    flat_cls = np.array(cls).reshape(-1).tolist()
    dim_cls = MultiArrayDimension()
    dim_cls.label = "class"
    dim_cls.size = cls_num
    dim_cls.stride = cls_num*1

    layout.dim.append(dim_cls)
    data_array.data += flat_cls

    for contour in contours:
        contour_num = len(contour)
        dim_contour = MultiArrayDimension()
        dim_contour.label = "contour"
        dim_contour.size = contour_num
        dim_contour.stride = contour_num*2
        flat_contour = np.array(contour).reshape(-1).tolist()

        layout.dim.append(dim_contour)
        data_array.data += flat_contour

    data_array.layout = layout

    return data_array

def RosInt32MultiArrayToYoloList(data_array):
    start_index = 0
    xyxy = [] 
    contours = []
    conf = []
    cls = []
    if data_array.layout.dim[0].size != 0:
        for dim in data_array.layout.dim:
            if dim.label == "xyxy":
                xyxy = data_array.data[start_index:start_index+dim.stride]
                xyxy = np.array(xyxy).reshape(-1,int(dim.stride/dim.size))
                start_index += dim.stride
            
            if dim.label == "confidence":
                conf = data_array.data[start_index:start_index+dim.stride]
                conf = np.array(conf).reshape(-1)/1000
                start_index += dim.stride

            if dim.label == "class":
                cls = data_array.data[start_index:start_index+dim.stride]
                cls = np.array(cls).reshape(-1)
                start_index += dim.stride

            if dim.label == "contour":
                contour = data_array.data[start_index:start_index+dim.stride]
                contour = np.array(contour).reshape(-1,1,int(dim.stride/dim.size))
                start_index += dim.stride
                contours.append(contour)

    return xyxy, contours, conf, cls

def tfm2pose(tfm):
    pose = Pose()
    pose.position.x = tfm[0,3]
    pose.position.y = tfm[1,3]
    pose.position.z = tfm[2,3]
    q = quaternion_from_matrix(tfm)
    pose.orientation.x = q[0]
    pose.orientation.y = q[1]
    pose.orientation.z = q[2]
    pose.orientation.w = q[3]
    return pose

def pose2tfm(pose):
    tfm = concatenate_matrices(translation_matrix((pose.position.x,pose.position.y,pose.position.z)), 
                                                    quaternion_matrix((pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w)))
    return tfm

def tfms2poses(Tfms):
    Poses = []
    for tfm in Tfms:
        pose = tfm2pose(tfm)
        Poses.append(pose)
    return Poses

def poses2tfms(Poses):
    tfms = []
    for pose in Poses:
        tfm = np.eye(4)
        
        tfm[0,3] = pose.position.x
        tfm[1,3] = pose.position.y
        tfm[2,3] = pose.position.z

        q = [pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w]

        rot = quaternion_matrix(q)
        tfm[:3,:3] = rot[:3,:3]
        tfms.append(tfm)
    return tfms

def multiply_poses(pose1, pose2):

    tfm1,tfm2 = poses2tfms([pose1,pose2])
    result_tfm = np.matmul(tfm1, tfm2)

    result_pose = Pose()
    result_pose.orientation.x, result_pose.orientation.y, result_pose.orientation.z, result_pose.orientation.w = quaternion_from_matrix(result_tfm)
    result_pose.position.x, result_pose.position.y, result_pose.position.z = result_tfm[:3, 3]

    return result_pose

