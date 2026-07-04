import cv2
import numpy as np
import copy 

from .ok_file import *

class AI_Utils:
    def __init__(self):
        self.pastel_colors = [  [234, 188, 39], 
                                [199, 160, 33], 
                                [22, 38, 241], 
                                [27, 234, 243], 
                                [169, 204, 69], 
                                [144, 174, 58], 
                                [51, 189, 230], 
                                [0, 126, 211], 
                                [219, 228, 78], 
                                [185, 192, 61], 
                                [90, 114, 231], 
                                [64, 85, 192], 
                                [182, 133, 232], 
                                [173, 102, 213], 
                                [241, 104, 98], 
                                [199, 36, 27], 
                                [94, 109, 78], 
                                [80, 93, 66], 
                                [166, 247, 223], 
                                [166, 247, 223], 
                                [141, 210, 190]]
    
    def draw_content(self,input_img, xyxy, contours, conf, cls, names):
        output_img = copy.deepcopy(input_img)

        for i,xy in enumerate(xyxy):
            text = f"{names[cls[i]]} {conf[i]:0.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            font_thickness = 1
            test_pos = (xy[0], xy[1])
            color = self.pastel_colors[cls[i]]

            cv2.rectangle(output_img, (xy[0], xy[1]), (xy[2], xy[3]), color, 2)
            text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
            cv2.rectangle(output_img, (test_pos[0], test_pos[1]-text_size[1]), (test_pos[0]+text_size[0], test_pos[1]), color, cv2.FILLED)
            cv2.putText(output_img, text, test_pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), font_thickness)

            overlay = output_img.copy()
            cv2.drawContours(overlay, [contours[i]], -1, color, thickness=cv2.FILLED)
            output_img = cv2.addWeighted(overlay, 0.5, output_img, 1 - 0.5, 0)

        return output_img
    

class Setcolorparameter:
    """
    run()        : activate in While loop, retrun continue tag
    file_path    : to directory 
    Single Image : Name = name including image type
    Multi Image  : Name = image name without type (Only .png)
    Realtime     : Update image using set_img()
    """
    def __init__(self,file_path, json_name,img_name, real_time = False, multi_image = False, number = 0):
        
        self.file_path = file_path
        self.img_name = img_name
        self.json_name = json_name
        self.num = number
        self.image = np.zeros((50,50))

        self.data = {
            "description": "Upper and Lower HSV Range",
            "HSV1": {
                "Upper" : [0,0,0],
                "Lower" : [0,0,0]
            },
            "HSV2": {
                "Upper" : [0,0,0],
                "Lower" : [0,0,0]
            }
        }

        self.real_time = real_time
        self.multi_image = multi_image
        self.first_time = True

        self.hsv1_u = [0,0,0]
        self.hsv1_l = [0,0,0]
        self.hsv2_u = [0,0,0]
        self.hsv2_l = [0,0,0]

        cv2.namedWindow("Trackbars", cv2.WINDOW_NORMAL)
        
        cv2.createTrackbar("U - H1","Trackbars", 0,179,self.nothing)
        cv2.createTrackbar("U - S1","Trackbars", 0,255,self.nothing)
        cv2.createTrackbar("U - V1","Trackbars", 0,255,self.nothing)
        cv2.createTrackbar("L - H1","Trackbars", 0,179,self.nothing)
        cv2.createTrackbar("L - S1","Trackbars", 0,255,self.nothing)
        cv2.createTrackbar("L - V1","Trackbars", 0,255,self.nothing)
        cv2.createTrackbar("Seperate","Trackbars", 0,1,self.nothing)
        cv2.createTrackbar("U - H2","Trackbars", 0,179,self.nothing)
        cv2.createTrackbar("U - S2","Trackbars", 0,255,self.nothing)
        cv2.createTrackbar("U - V2","Trackbars", 0,255,self.nothing)
        cv2.createTrackbar("L - H2","Trackbars", 0,179,self.nothing)
        cv2.createTrackbar("L - S2","Trackbars", 0,255,self.nothing)
        cv2.createTrackbar("L - V2","Trackbars", 0,255,self.nothing)

        cv2.createTrackbar("Seperate","Trackbars", 0,1,self.nothing)
        
        self.load_check_json()


    def nothing(self,_):
        pass

    def load_check_json(self):
        data_from_file = read_json(f"{self.file_path}/{self.json_name}.json")
        if data_from_file is not None:
            if "HSV1" in data_from_file and "HSV2" in data_from_file:
                self.data = data_from_file
            else:
                print(f"JSON format is incorrect. Missing required keys.")

        cv2.setTrackbarPos("U - H1","Trackbars",self.data['HSV1']['Upper'][0])
        cv2.setTrackbarPos("U - S1","Trackbars",self.data['HSV1']['Upper'][1])
        cv2.setTrackbarPos("U - V1","Trackbars",self.data['HSV1']['Upper'][2])
        cv2.setTrackbarPos("L - H1","Trackbars",self.data['HSV1']['Lower'][0])
        cv2.setTrackbarPos("L - S1","Trackbars",self.data['HSV1']['Lower'][1])
        cv2.setTrackbarPos("L - V1","Trackbars",self.data['HSV1']['Lower'][2])
        cv2.setTrackbarPos("U - H2","Trackbars",self.data['HSV2']['Upper'][0])
        cv2.setTrackbarPos("U - S2","Trackbars",self.data['HSV2']['Upper'][1])
        cv2.setTrackbarPos("U - V2","Trackbars",self.data['HSV2']['Upper'][2])
        cv2.setTrackbarPos("L - H2","Trackbars",self.data['HSV2']['Lower'][0])
        cv2.setTrackbarPos("L - S2","Trackbars",self.data['HSV2']['Lower'][1])
        cv2.setTrackbarPos("L - V2","Trackbars",self.data['HSV2']['Lower'][2])


        self.hsv1_u = self.data['HSV1']['Upper']
        self.hsv1_l = self.data['HSV1']['Lower']
        self.hsv2_u = self.data['HSV2']['Upper']
        self.hsv2_l = self.data['HSV2']['Lower']
    
    def save_color_json(self):
        save_data = self.data
        save_data['HSV1']['Upper'] = self.hsv1_u
        save_data['HSV1']['Lower'] = self.hsv1_l
        save_data['HSV2']['Upper'] = self.hsv2_u
        save_data['HSV2']['Lower'] = self.hsv2_l

        write_json(save_data,f"{self.file_path}/{self.json_name}.json")
    
    def read_img(self):
        if not self.real_time:
            if not self.multi_image:
                if self.first_time:
                    self.image = cv2.imread(f'{self.file_path}/{self.img_name}')
                    self.first_time = False
            else:
                self.image = cv2.imread(f'{self.file_path}/{self.img_name}{self.num}.png')

                if self.image is None: 
                    if self.num > 0:
                        self.num -=1
                        self.image = cv2.imread(f'{self.file_path}/{self.img_name}{self.num}.png')
                    elif self.num < 0:
                        self.num +=1
                        self.image = cv2.imread(f'{self.file_path}/{self.img_name}{self.num}.png')
                else: 
                    pass

    def set_img(self, img):
        self.image = img
    
    def get_trackbar_value(self):
        self.hsv1_u[0] = cv2.getTrackbarPos("U - H1","Trackbars")
        self.hsv1_u[1] = cv2.getTrackbarPos("U - S1","Trackbars")
        self.hsv1_u[2] = cv2.getTrackbarPos("U - V1","Trackbars")
        self.hsv1_l[0] = cv2.getTrackbarPos("L - H1","Trackbars")
        self.hsv1_l[1] = cv2.getTrackbarPos("L - S1","Trackbars")
        self.hsv1_l[2] = cv2.getTrackbarPos("L - V1","Trackbars")
        self.hsv2_u[0] = cv2.getTrackbarPos("U - H2","Trackbars")
        self.hsv2_u[1] = cv2.getTrackbarPos("U - S2","Trackbars")
        self.hsv2_u[2] = cv2.getTrackbarPos("U - V2","Trackbars")
        self.hsv2_l[0] = cv2.getTrackbarPos("L - H2","Trackbars")
        self.hsv2_l[1] = cv2.getTrackbarPos("L - S2","Trackbars")
        self.hsv2_l[2] = cv2.getTrackbarPos("L - V2","Trackbars")
               
    def run(self):

        self.read_img()
        self.get_trackbar_value()

        lower_color1 = np.array(self.hsv1_l)
        upper_color1 = np.array(self.hsv1_u)
        lower_color2 = np.array(self.hsv2_l)
        upper_color2 = np.array(self.hsv2_u)
        
        blurred_frame = cv2.GaussianBlur(self.image, (21,21),0)
    
        hsv = cv2.cvtColor(blurred_frame, cv2.COLOR_BGR2HSV)

        mask_hsv1 = cv2.inRange(hsv, lower_color1, upper_color1)
        mask_hsv2 = cv2.inRange(hsv, lower_color2, upper_color2)
        mask_hsv1_thresh_color = cv2.bitwise_and(self.image, cv2.cvtColor(mask_hsv1, cv2.COLOR_GRAY2BGR))
        mask_hsv2_thresh_color = cv2.bitwise_and(self.image, cv2.cvtColor(mask_hsv2, cv2.COLOR_GRAY2BGR))

        sum_mask = mask_hsv1+mask_hsv2
        sum_mask = cv2.cvtColor(sum_mask, cv2.COLOR_GRAY2BGR)
        sum_thresh_color = cv2.bitwise_and(self.image, sum_mask)
        # cv2.putText(redmaskC, "RED" , (1000,60),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,255),5)

        original_img = self.image

        numpy_horizontal = np.hstack((img_resize(original_img,50), img_resize(cv2.cvtColor(mask_hsv1, cv2.COLOR_GRAY2BGR),50)))
        numpy_horizontal = np.hstack((numpy_horizontal, img_resize(mask_hsv1_thresh_color,50)))

        numpy_horizontal2 = np.hstack((img_resize(sum_thresh_color,50), img_resize(cv2.cvtColor(mask_hsv2, cv2.COLOR_GRAY2BGR),50)))
        numpy_horizontal2 = np.hstack((numpy_horizontal2, img_resize(mask_hsv2_thresh_color,50)))

        numpy_vertical = np.vstack((numpy_horizontal, numpy_horizontal2))

        cv2.putText(numpy_vertical, 'Command: "L" = Load JSON File, "S" = Save JSON File, "]" = Next pic, "[" = previous pic, "Q" = Quit', (20,numpy_vertical.shape[0]-50),cv2.FONT_HERSHEY_SIMPLEX,0.65,(255,255,150),2)
        ratio = 1800/numpy_vertical.shape[1]*100
        cv2.imshow('All', img_resize(numpy_vertical,ratio))

        waitkeyboard = cv2.waitKey(1)

        if waitkeyboard & 0xFF==ord(']'):
            self.num +=1
        if waitkeyboard & 0xFF==ord('['):
            if self.num >0:
                self.num -=1

        if waitkeyboard & 0xFF==ord('s'):
            self.save_color_json()

        if waitkeyboard & 0xFF==ord('l'):
            self.load_check_json()

        if waitkeyboard & 0xFF==ord('q'):
            self.load_check_json()
            print("\t===== ColorConfig File =====")
            print(f"HSV1_u : {self.data['HSV1']['Upper']}")
            print(f"HSV1_l : {self.data['HSV1']['Lower']}")
            print(f"HSV2_u : {self.data['HSV2']['Upper']}")
            print(f"HSV2_l : {self.data['HSV2']['Lower']}")
            print("\t\t===== End =====")

            cv2.destroyAllWindows()

            return False
        return True
    
class camera_calibration_class:
    """
    run_img     : For list of image name "chessboard_"
    run_reatime : capture real time image
                  Need cal to Process after capturing
    invert      : For Zivid chessboard
    """
    def __init__(self,img_directory_path,save_directory_path,save_name,width=7,height=6,square_size = 0.030,invert = True):
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        self.img_directory_path = img_directory_path
        self.save_directory_path = save_directory_path
        self.save_name = save_name
        self.width = width
        self.height = height

        self.objp = np.zeros((height*width, 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:width, 0:height].T.reshape(-1, 2)
        self.objp = self.objp * square_size

        self.objpoints = []  # 3d point in real world space
        self.imgpoints = []  # 2d points in image plane.

        self.first = True
        self.invert = invert

        self.img_shape = None

        self.data = {
            "description": "Camera Matrix and Distortion",
            "shape" : [1280,720],
            "cam": [[   1  , 0. , 1 ],
                    [   0. , 1  , 1 ],
                    [   0. , 0. , 1 ]],
            "dis": [0,  0,  0,  0, 0]
        }

    def run_img(self):
        max_num = get_max_file_number(self.img_directory_path,"chessboard_")
        print(max_num)
        for i in range(max_num):

            print(f"pic : {i}")
            img = cv2.imread(f'{self.img_directory_path}/chessboard_{i}.png')
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if self.invert:
                gray = cv2.bitwise_not(gray)


            ret, corners = cv2.findChessboardCorners(gray, (self.width, self.height), None)
            # print("corners : ",corners)
            if ret:
                self.objpoints.append(self.objp)

                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
                self.imgpoints.append(corners2)

                # Draw and display the corners
                img = cv2.drawChessboardCorners(img, (self.width, self.height), corners2, ret)
                # cv2.imshow('img', img)
                # cv2.waitKey(500)
                if self.first:
                    self.first = False
                    self.img_shape = gray.shape[::-1] # Ex.(1280,720)
                    cv2.imwrite(f'{self.img_directory_path}/calibrate_chessboard.png',img)
        print(f"gray.shape[::-1] : {gray.shape[::-1]}")
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(self.objpoints, self.imgpoints, self.img_shape, None, None)

        self.data["shape"] = list(self.img_shape)
        self.data["cam"] = mtx.tolist()
        self.data["dis"] = dist[0].tolist()

        print(f"Camera Matrix : {mtx}")
        print(f"Distortion : {dist[0]}")

        write_json(self.data,f"{self.save_directory_path}/{self.save_name}.json")
    
    def draw_detection(self,img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self.invert:
            gray = cv2.bitwise_not(gray)


        ret, corners = cv2.findChessboardCorners(gray, (self.width, self.height), None)
        # print("corners : ",corners)
        if ret:

            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
            img = cv2.drawChessboardCorners(img, (self.width, self.height), corners2, ret)

        return img

    def run_realtime(self,img):

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self.invert:
            gray = cv2.bitwise_not(gray)


        ret, corners = cv2.findChessboardCorners(gray, (self.width, self.height), None)
        # print("corners : ",corners)
        if ret:
            self.objpoints.append(self.objp)

            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
            self.imgpoints.append(corners2)

            # Draw and display the corners
            img = cv2.drawChessboardCorners(img, (self.width, self.height), corners2, ret)
            # cv2.imshow('img', img)
            # cv2.waitKey(500)
            if self.first:
                self.first = False
                self.img_shape = gray.shape[::-1] # Ex.(1280,720)
                cv2.imwrite(f'{self.img_directory_path}/{self.save_name}.png',img)

    def cal(self):

        if not self.first:
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(self.objpoints, self.imgpoints, self.img_shape, None, None)

            self.data["shape"] = list(self.img_shape)
            self.data["cam"] = mtx.tolist()
            self.data["dis"] = dist[0].tolist()

            print(f"Camera Matrix : {mtx}")
            print(f"Distortion : {dist[0]}")

            write_json(self.data,f"{self.save_directory_path}/{self.save_name}.json")
        else:
            print(f"No Data")

class HandEyeCalibration:
    """
    process_img : img-with ArBoardA3. robot_tfm-base2endeff tfm
    result : endeff2cam_tfm 
    """
    def __init__(self,camera_matrix,distortion):
        self.camera_matrix = camera_matrix
        self.distortion = distortion
        self.cam2board_tfms = []
        self.endeff2base_tfms = []

    def process_img(self,img,robot_tfm):
        tfm,img = arBoardA3_pose_esitmation(img,self.camera_matrix,self.distortion)

        if tfm is not None:
            print(f"pose num : {len(self.cam2board_tfms)}")
            self.cam2board_tfms.append(tfm)
            self.endeff2base_tfms.append(np.linalg.inv(robot_tfm))
        
    def invert_tfms(self,tfms):
        inverttfms = []
        for tfm in tfms:
            inverttfms.append(np.linalg.inv(tfm))

        return inverttfms
        
    def result(self):

        # endeff2cam
        self.in1_tfms = np.array(self.invert_tfms(self.endeff2base_tfms))
        self.in2_tfms = np.array(self.cam2board_tfms)
    
        # cam2endeff
        # self.in2_tfms = np.array(self.endeff2base_tfms)
        # self.in1_tfms = np.array(self.invert_tfms(self.cam2board_tfms))


        Rot_out,Pos_out = cv2.calibrateHandEye(self.in1_tfms[:,:3,:3],self.in1_tfms[:,:3,3],
                                                            self.in2_tfms[:,:3,:3],self.in2_tfms[:,:3,3])

        endeff2cam_tfm = np.eye(4)
        endeff2cam_tfm[:3,:3] = Rot_out
        endeff2cam_tfm[:3,3] = Pos_out.T
        return endeff2cam_tfm
    

def img_resize(img,scale_percent,w = 0,h = 0):
    # scale_percent = 50 # percent of original size
    if w == 0 or h == 0:
        width = int(img.shape[1] * scale_percent / 100)
        height = int(img.shape[0] * scale_percent / 100)
    else:
        width = w
        height = h
        
    dim = (width, height)
    
        # resize image
    resized = cv2.resize(img, dim, interpolation = cv2.INTER_AREA)
    return resized

def depfromcolor(mask,depth_image):
    _,alpha = cv2.threshold(mask,0,255,cv2.THRESH_BINARY)
    alpha[alpha == 255] = 1
    depth_image = depth_image*alpha
    return depth_image

def colorfromdep(rgb_img, depth_image, min_range,max_range):
    alpha_min = np.where(depth_image > min_range , 1, 0)
    alpha_max = np.where(depth_image < max_range , 1, 0)
    alpha = alpha_min*alpha_max
    alpha = np.expand_dims(alpha, axis=2)  # Shape will be (height, width, 1)
    rgb_img = rgb_img* alpha
    rgb_img = np.array(rgb_img,dtype=np.uint8)
    return rgb_img

def ar_pose_esitmation(frame, aruco_dict_type , matrix_coefficients, distortion_coefficients):
    ar_detected = False
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cv2.aruco_dict = cv2.aruco.Dictionary_get(aruco_dict_type)
    parameters = cv2.aruco.DetectorParameters_create()


    corners, ids, rejected_img_points = cv2.aruco.detectMarkers(gray, cv2.aruco_dict,parameters=parameters,
        cameraMatrix=matrix_coefficients,
        distCoeff=distortion_coefficients)
    
    ar_tfs = []
    
        # If markers are detected
    if len(corners) > 0:
        for i in range(0, len(ids)):
            # Estimate pose of each marker and return the values rvec and tvec---(different from those of camera coefficients)
            rvec, tvec, markerPoints = cv2.aruco.estimatePoseSingleMarkers(corners[i], 0.1, matrix_coefficients,
                                                                       distortion_coefficients)
            # print("tvec : ",tvec)
            # print("rvec : ",rvec)

            ar_tf = np.eye(4)
            ar_tf[:3, :3], _ = cv2.Rodrigues(rvec)
            ar_tf[ :3, 3] = np.asarray(tvec.reshape(1,3))

            ar_tfs.append(ar_tf)

            # print("Point : ", corners[i])
            M = cv2.moments(corners[i])
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            # print(cX)
            # print(cY)
            
            # Draw a square around the markers
            cv2.aruco.drawDetectedMarkers(frame, corners) 

            # Draw Axis
            cv2.aruco.drawAxis(frame, matrix_coefficients, distortion_coefficients, rvec, tvec, 0.01)  
            cv2.putText(frame, " X : "+str("{:.3f}".format(tvec[0][0][0])) , (cX+50, cY+50),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)
            cv2.putText(frame, " Y : "+str("{:.3f}".format(tvec[0][0][1])) , (cX+50, cY+70),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)
            cv2.putText(frame, " Z : "+str("{:.3f}".format(tvec[0][0][2])) , (cX+50, cY+90),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)
            cv2.putText(frame, " ID : "+str(ids[i]) , (cX+50, cY+110),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)

            cv2.putText(frame, " X : "+str("{:.3f}".format(tvec[0][0][0])) , (cX+50, cY+50),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)
            cv2.putText(frame, " Y : "+str("{:.3f}".format(tvec[0][0][1])) , (cX+50, cY+70),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)
            cv2.putText(frame, " Z : "+str("{:.3f}".format(tvec[0][0][2])) , (cX+50, cY+90),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)
            cv2.putText(frame, " ID : "+str(ids[i]) , (cX+50, cY+110),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)
            ar_detected = True
    return frame,ar_tfs,ar_detected

def create_board(markerSize,dict,id_list):
    x_shift = 0.1
    y_shift = 0.0375
    board_corners=[]

    board_corners.append(objpoints(markerSize,x_shift,y_shift))
    board_corners.append(objpoints(markerSize,x_shift,-y_shift))
    board_corners.append(objpoints(markerSize,-x_shift,-y_shift))
    board_corners.append(objpoints(markerSize,-x_shift,+y_shift))
    board_corners = np.array(board_corners,dtype=np.float32)
    board_ids = np.array(id_list, dtype=np.int32)
    board = cv2.aruco.Board_create(board_corners,dict, board_ids )
    return board

def objpoints(markerSize,x_shift,  y_shift):
    corner_dis = markerSize/2
    
    arconers = np.array([[-corner_dis+x_shift, corner_dis+y_shift,0],
            [corner_dis+x_shift, corner_dis+y_shift,0],
            [corner_dis+x_shift, -corner_dis+y_shift,0],
            [-corner_dis+x_shift, -corner_dis+y_shift,0]])
    
    return arconers

def display_img(img,scale,time):
    cv2.imshow('img', img_resize(img,scale))
    waitkeyboard = cv2.waitKey(time)


def arBoardA3_pose_esitmation(input_img,camera_matrix,distortion,display = False):
    """
    GridBoard((14, 10), 0.0216, 0.0058, arucoDictA3)
    """

    arucoDictA3 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    arucoParams = cv2.aruco.DetectorParameters() 

    boardA3 = cv2.aruco.GridBoard((14, 10), 0.0216, 0.0058, arucoDictA3)

    img = copy.deepcopy(input_img)
    (corners, ids,rejected)= cv2.aruco.detectMarkers(img,arucoDictA3,parameters=arucoParams)
    
    complete_tag = False
    if len(corners) > 0:
        cv2.aruco.drawDetectedMarkers(img,corners,ids)
        rvec=None
        tvec=None
        _,rvec,tvec = cv2.aruco.estimatePoseBoard( corners, ids, boardA3, camera_matrix, distortion,rvec,tvec)

        if rvec is not None and tvec is not None:
            

            offset_x=0.5*((0.0216*14)+(0.0058*(14-1))) #+0.0025
            offset_y=0.5*((0.0216*10)+(0.0058*(10-1)))
            offset_tfm = np.eye(4)
            offset_tfm[0,3] = offset_x
            offset_tfm[1,3] = offset_y

            rot, _ = cv2.Rodrigues(rvec)
            rot_tfm = np.eye(4)
            rot_tfm[:3,:3] = rot
            global_offset = np.matmul(rot_tfm,offset_tfm)

            tvec[0]=tvec[0]+global_offset[0,3]
            tvec[1]=tvec[1]+global_offset[1,3]
            tvec[2]=tvec[2]+global_offset[2,3]
            
            cv2.drawFrameAxes( img, camera_matrix, distortion, rvec, tvec, 0.08 )
            # cv2.aruco.drawAxis( img, camera_matrix, hikrobot_distortion_coefficients, rvec, tvec, 0.08 )
            
            if display:
                display_img(img)


            
            tvec = np.asarray(tvec).reshape(3)
            tfm =np.eye(4)
            tfm[:3,:3] = rot
            tfm[:3,3] = tvec
            complete_tag = True

    
    if complete_tag:
        return tfm,img
    else:
        return None,img
    

def undistortImage(img,cmtx,dist):
    h, w= img.shape[:2]
    new_cmtx,roi=cv2.getOptimalNewCameraMatrix(cmtx,dist,(w,h),1,(w,h))
    x,y,w,h=roi
    dst=cv2.undistort(img,cmtx,dist,None,new_cmtx)
    dst=dst[y:y+h,x:x+w]
    return (new_cmtx,dst)
