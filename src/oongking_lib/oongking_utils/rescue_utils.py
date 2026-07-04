from .ok_cv2 import *
from .ok_file import *
from .ok_math import *
from .ok_o3d import *
from .ok_ros import *
from .ok_deco import *

from sensor_msgs.msg import CameraInfo

class package_state:
        def __init__(self):
            self.num_state = {
                0 : "PENDING",      # PENDING         = 0   # The goal has yet to be processed by the action server
                1 : "ACTIVE",       # ACTIVE          = 1   # The goal is currently being processed by the action server
                2 : "PREEMPTED",    # PREEMPTED       = 2   # The goal received a cancel request after it started executing and has since completed its execution (Terminal State)    
                3 : "SUCCEEDED",    # SUCCEEDED       = 3   # The goal was achieved successfully by the action server (Terminal State)    
                4 : "ABORTED",      # ABORTED         = 4   # The goal was aborted during execution by the action server due to some failure (Terminal State)
                5 : "REJECTED",     # REJECTED        = 5   # The goal was rejected by the action server without being processed, because the goal was unattainable or invalid (Terminal State)
                6 : "PREEMPTING",   # PREEMPTING      = 6   # The goal received a cancel request after it started executing and has not yet completed execution    
                7 : "RECALLING",    # RECALLING       = 7   # The goal received a cancel request before it started executing, but the action server has not yet confirmed that the goal is canceled    
                8 : "RECALLED",     # RECALLED        = 8   # The goal received a cancel request before it started executing and was successfully cancelled (Terminal State)
                9 : "LOST"          # LOST            = 9   # An action client can determine that a goal is LOST. This should not be sent over the wire by an action server
            }
            
            self.id = []
            self.state = []
            self.previous = []
        
        def set_previous(self):
            self.previous = copy.deepcopy(self.id)
            # print(f"$$$$$$$$$$$$$$$$$$$$$$ new_ids : {len(new_ids)}")
            # print(f"################### self.id : {self.id}")
        
        def add_status(self,id,state):
            self.id.append(id)
            self.state.append(state)
        
        def checklimit(self):
            if len(self.id)>10:
                self.id.pop(0)
                self.state.pop(0)

        def get_last_state(self):
            # print(f"self.previous : {self.previous}")
            # print(f"self.id : {self.id}")

            new_ids = [item for item in self.id if item not in self.previous]
            # print(f"new_ids : {new_ids}")
            if new_ids != []:
                index = self.id.index(new_ids[-1])

                return self.num_state[self.state[index]]
            else:
                None
                
class auto_task_info:
    """
     mode_index, type, task, map, obj_index, cam_dir, cam_angle
    """
    def __init__(self):
        self.storage_auto = [] # type, task, map, obj_index, cam_dir, cam_angle

        self.auto_selected = [1,   # mode_index
                              0,0, # type, task
                              0,0, # map, obj_index
                              2,1] # cam_dir, cam_angle
        
        self.mode_index ={ 1 : "auto_type",
                           2 : "task",
                           3 : "map",
                           4 : "obj_index",
                           5 : "cam_dir",
                           6 : "cam_angle"}
        self.mode_name = {v: k for k, v in self.mode_index.items()}


        self.type_index = { 0 : "set_pose",
                            1 : "scan_pose",
                            2 : "odom_pose" }
        self.type_name = {v: k for k, v in self.type_index.items()}

        self.task_index = { 0 : "linearTask",
                            1 : "omniTask"}
        self.task_name = {v: k for k, v in self.task_index.items()}


        self.map_index = { 0 : "ContinousRamp",
                           1 : "CrossingRamp",
                           2 : "Krail",
                           3 : "SandGravel",
                           4 : "Traverse",
                           5 : "Hurdles",
                           6 : "Stairs",
                           7 : "Doors",
                           8 : "AvoidHoles",
                           9 : "Labyrinth"}
        self.map_name = {v: k for k, v in self.map_index.items()}
        

        self.cam_dir_index = {  0 : "left2",
                                1 : "left1",
                                2 : "cen",
                                3 : "right1",
                                4 : "right2"}
        self.cam_dir_name = {v: k for k, v in self.cam_dir_index.items()}
        
        self.cam_angel_index = {0 : "bot",
                                1 : "mid",
                                2 : "top"}
        self.cam_angel_name = {v: k for k, v in self.cam_angel_index.items()}

    def receive_data(self,receive_data):
        self.storage_auto = np.array(receive_data).reshape((-1,6)).tolist()
    
    def update_command(self):
        num = self.get_store_num()
        if num == 0:
            return False
        else:
            self.auto_selected[1:] = self.storage_auto.pop(0)
            return True
    
    def remove_command(self):
        num = self.get_store_num()
        if num == 0:
            self.reset()
        else:
            self.auto_selected[1:] = self.storage_auto.pop(-1)

    def sent_data(self):
        return np.array(self.storage_auto).flatten().tolist()

    def store_data(self):
        self.storage_auto.append(self.auto_selected[1:])
        self.clear_current_stage()
    
    def get_store_num(self):
        return len(self.storage_auto)
    
    def increase_mode(self):
        self.auto_selected[0] +=1
    
    def decrease_mode(self):
        self.auto_selected[0] -=1

    def increase_selected(self):
        self.auto_selected[self.auto_selected[0]] += 1
    
    def decrease_selected(self):
        self.auto_selected[self.auto_selected[0]] -= 1
    
    def get_type_name(self):
        return self.type_index[self.auto_selected[1]]

    def get_task_name(self):
        return self.task_index[self.auto_selected[2]]

    def get_map_name(self):
        return self.map_index[self.auto_selected[3]]

    def get_obj_index(self):
        return self.auto_selected[4]

    def get_arm_setpoint_name(self):
        return f"auto_{self.cam_dir_index[self.auto_selected[5]]}_{self.cam_angel_index[self.auto_selected[6]]}"

    def get_names(self):
        return [self.mode_index[self.auto_selected[0]],
                self.type_index[self.auto_selected[1]],
                self.task_index[self.auto_selected[2]],
                self.map_index[self.auto_selected[3]],
                f"{self.auto_selected[4]}",
                self.cam_dir_index[self.auto_selected[5]],
                self.cam_angel_index[self.auto_selected[6]]]

    def reset(self):
        self.auto_selected = [1,   # mode_index
                              0,0, # type, task
                              0,0, # map, obj_index
                              2,1] # cam_dir, cam_angle
        self.storage_auto = []
    
    def clear_current_stage(self):
        self.auto_selected = [1,   # mode_index
                              0,0, # type, task
                              0,0, # map, obj_index
                              2,1] # cam_dir, cam_angle
    
    def limit(self):
        # mode_index
        if self.auto_selected[0]< 1:
            self.auto_selected[0] = 1
        elif self.auto_selected[0] >= len(self.mode_index):
            self.auto_selected[0] = len(self.mode_index)
        # type
        if self.auto_selected[1]< 0:
            self.auto_selected[1] = 0
        elif self.auto_selected[1] >= len(self.type_index):
            self.auto_selected[1] = len(self.type_index)-1
        # task
        if self.auto_selected[2]< 0:
            self.auto_selected[2] = 0
        elif self.auto_selected[2] >= len(self.task_index):
            self.auto_selected[2] = len(self.task_index)-1
        # map
        if self.auto_selected[3]< 0:
            self.auto_selected[3] = 0
        elif self.auto_selected[3] >= len(self.map_index):
            self.auto_selected[3] = len(self.map_index)-1
        # obj
        if self.auto_selected[4]< 0:
            self.auto_selected[4] = 0
        elif self.auto_selected[4] >= 11:
            self.auto_selected[4] = 10
        # cam_dir
        if self.auto_selected[5]< 0:
            self.auto_selected[5] = 0
        elif self.auto_selected[5] >= len(self.cam_dir_index):
            self.auto_selected[5] = len(self.cam_dir_index)-1
        # cam_angle
        if self.auto_selected[6]< 0:
            self.auto_selected[6] = 0
        elif self.auto_selected[6] >= len(self.cam_angel_index):
            self.auto_selected[6] = len(self.cam_angel_index)-1

    
class objectStatus:
    """
        num, wood, inspect, extract
        0: Can't Class, 1: Wood, 2: Inspect(Green), 3: extract(Blue), 4:Emer
    """
    def __init__(self, in_num = 0):
        self.num = 0
        self.wood = False
        self.inspect = False
        self.extract = False
        self.emer = False
        self.name = ""

        self.enum = {   0: "Can't Class", 
                        1: "Wood", 
                        2: "Inspect(Green)", 
                        3: "extract(Blue)",
                        4: "Emer(Red)"}

        self.set_type(in_num)


    def set_type(self,num):
        self.num = num
        if num ==0:
            self.wood = False
            self.inspect = False
            self.extract = False
            self.emer = False
            self.name = ""
        if num == 1:
            self.wood = True
            self.inspect = False
            self.extract = False
            self.emer = False
            self.name = "Wood"
        if num == 2:
            self.wood = False
            self.inspect = True
            self.extract = False
            self.emer = False
            self.name = "Inspect"
        if num == 3:
            self.wood = False
            self.inspect = False
            self.extract = True
            self.emer = False
            self.name = "Extract"

        if num == 4:
            self.wood = False
            self.inspect = False
            self.extract = False
            self.emer = True
            self.name = "Emer"

        
    def reset(self):
        self.num = 0
        self.wood = False
        self.inspect = False
        self.extract = False
        self.emer = False
        self.name = ""


class l515_cam(Ros_cam):
    def __init__(self,cam_config_path = None,rgb_compressed_topic = "/camera/color/image_raw/compressed",dep_raw_topic = "/camera/aligned_depth_to_color/image_raw",sub_regis_tag = True,
                 use_json = True, camera_info_topic = "/camera/aligned_depth_to_color/camera_info", camera_info_timeout = 5.0):

        #topic
        if cam_config_path is not None:
            data,img_shape,cam_matrix,distortion = read_camera_matrix(cam_config_path)
            cam_matrix = np.array(cam_matrix)
            distortion = np.array(distortion)
        else:
            rospy.logwarn("L515 Not have camera info json : Using Predefine")
            distortion = np.array([0.1699964702129364, -0.5358018279075623, -0.0038092010654509068, -0.0005030197207815945, 0.5055374503135681])
            cam_matrix = np.array([[601.2960205078125, 0.0, 334.000732421875],
                                        [0.0, 601.7396850585938, 239.35879516601562],
                                        [0.0, 0.0, 1.0]])
            img_shape = [640,480]

        super().__init__("L515",rgb_compressed_topic,dep_raw_topic,cam_matrix,distortion,rgb_rotate = True,dep_rotate=True,sub_regis_tag=sub_regis_tag)

        self.blank_img = np.zeros((img_shape[1],img_shape[0],3), np.uint8)

        # Camera intrinsics source: use_json True -> preset config above (default,
        # keeps existing behaviour), False -> overwrite K (and canvas size) ONCE from
        # the live camera_info so it always matches the actually-streamed resolution.
        if not use_json:
            self.update_intrinsic_from_camera_info(camera_info_topic, camera_info_timeout)

    def update_intrinsic_from_camera_info(self, topic = "/camera/aligned_depth_to_color/camera_info", timeout = 5.0):
        """One-shot: overwrite self.camMatrix (and blank_img) from a live camera_info.
        Returns True on success; on timeout keeps the preset (JSON/predefine) values."""
        try:
            ci = rospy.wait_for_message(topic, CameraInfo, timeout=timeout)
        except rospy.ROSException:
            rospy.logwarn(f"L515 use_json=False but no {topic} within {timeout}s; keeping preset camMatrix")
            return False

        self.camMatrix = np.array(ci.K, dtype=np.float64).reshape(3, 3)
        if ci.width > 0 and ci.height > 0:
            self.blank_img = np.zeros((ci.height, ci.width, 3), np.uint8)
        rospy.loginfo(f"L515 camMatrix from live {topic}: {ci.width}x{ci.height} "
                      f"fx={self.camMatrix[0,0]:.1f} fy={self.camMatrix[1,1]:.1f} "
                      f"cx={self.camMatrix[0,2]:.1f} cy={self.camMatrix[1,2]:.1f}")
        return True

class Qr_right_cam(Ros_cam):
    def __init__(self,cam_config_path = None,rgb_compressed_topic = "/qr_cam_right/image_raw/compressed",sub_regis_tag = False):
        
        #topic 
        if cam_config_path is not None:
            data,img_shape,cam_matrix,distortion = read_camera_matrix(cam_config_path)
            cam_matrix = np.array(cam_matrix)
            distortion = np.array(distortion)
        else:
            rospy.logwarn("Qr_Right_cam Not have camera info json : Using Predefine")
            distortion = np.array([0.1699964702129364, -0.5358018279075623, -0.0038092010654509068, -0.0005030197207815945, 0.5055374503135681])
            cam_matrix = np.array([[601.2960205078125, 0.0, 334.000732421875],
                                        [0.0, 601.7396850585938, 239.35879516601562],
                                        [0.0, 0.0, 1.0]])
            img_shape = [640,480]

        super().__init__("Qr_Right_cam",rgb_compressed_topic,None,cam_matrix,distortion,rgb_rotate = False,dep_rotate=False,sub_regis_tag=sub_regis_tag)
            
        self.blank_img = np.zeros((img_shape[1],img_shape[0],3), np.uint8)

class Qr_left_cam(Ros_cam):
    def __init__(self,cam_config_path = None,rgb_compressed_topic = "/qr_cam_left/image_raw/compressed",sub_regis_tag = False):
        
        #topic 
        if cam_config_path is not None:
            data,img_shape,cam_matrix,distortion = read_camera_matrix(cam_config_path)
            cam_matrix = np.array(cam_matrix)
            distortion = np.array(distortion)
        else:
            rospy.logwarn("Qr_left_cam Not have camera info json : Using Predefine")
            distortion = np.array([0.1699964702129364, -0.5358018279075623, -0.0038092010654509068, -0.0005030197207815945, 0.5055374503135681])
            cam_matrix = np.array([[601.2960205078125, 0.0, 334.000732421875],
                                        [0.0, 601.7396850585938, 239.35879516601562],
                                        [0.0, 0.0, 1.0]])
            img_shape = [640,480]

        super().__init__("Qr_left_cam",rgb_compressed_topic,None,cam_matrix,distortion,rgb_rotate = False,dep_rotate=False,sub_regis_tag=sub_regis_tag)
            
        self.blank_img = np.zeros((img_shape[1],img_shape[0],3), np.uint8)

def objMask_gen(img,pcd,cam_matrix,box):
    """
    return BGRA : A is mask
    """
    img_shape = img.shape[:2]
    if box is not None:
        pcd = pcd.crop(box)
    
    depthoutputimg = np.full(img_shape[:2], 0,np.uint8)
    print(f"depthoutputimg : {depthoutputimg.shape}")
    img_points,_ = cv2.projectPoints(np.array(pcd.points),
                    np.zeros((3, 1), np.float32),
                    np.zeros((3, 1), np.float32),
                    cam_matrix,
                    None)

    img_points = np.array(img_points,dtype=np.uint32).reshape((-1,2))
    img_points=np.flip(img_points,1)

    img_points[:,0] = numpy.clip(img_points[:,0], 0, img_shape[0]-1)
    img_points[:,1] = numpy.clip(img_points[:,1], 0, img_shape[1]-1)

    depthoutputimg[tuple(zip(*img_points))] = 255

    img = cv2.bitwise_and(img, cv2.cvtColor(depthoutputimg, cv2.COLOR_GRAY2BGR))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    img[:,:,3] = depthoutputimg

    return img