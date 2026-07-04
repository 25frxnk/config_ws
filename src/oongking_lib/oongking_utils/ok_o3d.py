import numpy as np
import open3d as o3d
import copy 
from .ok_math import *


# variable
Realcoor = o3d.geometry.TriangleMesh.create_coordinate_frame(0.1,(0,0,0))

# class
class sphere:
    def __init__(self, center, color):
        self.pcd = o3d.geometry.TriangleMesh.create_sphere(radius = 0.01)
        self.pcd.compute_vertex_normals()
        self.pcd.translate((center[0], center[1], center[2]), relative=False)
        self.pcd.paint_uniform_color(color)

class Arrow:
    def __init__(self, center, dir, scale, color,lenth = 0.25):
        self.pcd = o3d.geometry.TriangleMesh.create_arrow(cylinder_radius=0.01, cone_radius=0.015, cylinder_height=lenth*0.1 + lenth*3/4*scale, cone_height=lenth*0.05 + lenth*1/4*scale, resolution=20, cylinder_split=4, cone_split=1)
        self.pcd.compute_vertex_normals()
        rot = rotation_matrix_from_vectors([0,0,1],dir)[0]
        tfm = np.eye(4)
        tfm[:3,:3] = rot
        tfm[:3,3] = center
        self.pcd.transform(tfm)
        self.pcd.paint_uniform_color(color)

class icp_pose_estimate:
    def __init__(self,source_model,target_model,s_down = True ,t_down = True,voxel = 0.001):
        self.voxel_size = voxel

        if s_down:
            source_model = source_model.voxel_down_sample(self.voxel_size)
        if t_down:
            target_model = target_model.voxel_down_sample(self.voxel_size)

        self.source, self.source_fpfh = self.preprocess_point_cloud(source_model)
        self.target, self.target_fpfh = self.preprocess_point_cloud(target_model)
    
    def preprocess_point_cloud(self,pcd):

        radius_normal = self.voxel_size * 2
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

        radius_feature = self.voxel_size * 5
        pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))
        return pcd, pcd_fpfh

    def estimate(self,threshold = 3,pre_tf = []):

        distance_threshold = self.voxel_size * 1.5
        # threshold = distance_threshold*5
        limit = 0

        round = 0

        if pre_tf == []:
            # Global estimate
            result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
                                        self.source, self.target, self.source_fpfh, self.target_fpfh, True, distance_threshold,
                                        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),3, 
                                        [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                                        o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold)], 
                                        o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))

            # evaluate after global pose estimate
            # fitness >, inlier_rmse <
            evaluation = o3d.pipelines.registration.evaluate_registration(self.source, self.target, threshold, result.transformation)
            # print(f"=====PRE=====")
            # print(f"fitness : {evaluation.fitness}")
            # print(f"inlier_rmse : {evaluation.inlier_rmse}")
            
            # Point to plane estimate   need pre_tfm
            pre_tf = result.transformation

        tf_buff = pre_tf
        while True:

            reg_p2l = o3d.pipelines.registration.registration_icp(
                                        self.source, self.target, threshold, tf_buff,
                                        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                                        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=2000))
            print(f"{round} : reg_p2l.fitness : {reg_p2l.fitness}")
            print(f"{round} : reg_p2l.inlier_rmse : {reg_p2l.inlier_rmse}")


            tf_buff = reg_p2l.transformation
            reg_p2p = o3d.pipelines.registration.registration_icp(
                                        self.source, self.target, threshold, tf_buff,
                                        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                                        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=2000))
            print(f"{round} : reg_p2p.fitness : {reg_p2p.fitness}")
            print(f"{round} : reg_p2p.inlier_rmse : {reg_p2p.inlier_rmse}")

            
            tf_buff = reg_p2p.transformation
            

            round +=1
            if round > limit : # or (reg_p2l.fitness == 0.0 and reg_p2l.inlier_rmse == 0.0):
                print(f"=====Result=====")
                print(f"fitness : {reg_p2p.fitness}")
                print(f"inlier_rmse : {reg_p2p.inlier_rmse}")
                break

        return reg_p2p.transformation,reg_p2p.fitness

class icp_pose_estimat_tensor:
    """
    method : 'PointToPoint','PointToPlane'
    """
    def __init__(self,source_model,target_model,voxel_sizes = [0.1, 0.05, 0.025,0.01,0.005], max_dis = [0.3, 0.15, 0.075,0.03,0.015], method = 'PointToPoint',iter_num = 25,print_tag = False):

        self.source = o3d.t.geometry.PointCloud.from_legacy(source_model, o3d.core.float64)
        self.target = o3d.t.geometry.PointCloud.from_legacy(target_model, o3d.core.float64)

        self.voxel_sizes = o3d.utility.DoubleVector(voxel_sizes)

        # List of Convergence-Criteria for Multi-Scale ICP:
        self.criteria_list = [
            o3d.t.pipelines.registration.ICPConvergenceCriteria(relative_fitness=0.00001,relative_rmse=0.001,max_iteration=iter_num),
            o3d.t.pipelines.registration.ICPConvergenceCriteria(0.00001, 0.0001, iter_num),
            o3d.t.pipelines.registration.ICPConvergenceCriteria(0.00001, 0.00001, iter_num),
            o3d.t.pipelines.registration.ICPConvergenceCriteria(0.00001, 0.000001, iter_num),
            o3d.t.pipelines.registration.ICPConvergenceCriteria(0.00001, 0.0000001, iter_num)
        ]

        # `max_correspondence_distances` for Multi-Scale ICP (o3d.utility.DoubleVector):
        self.max_correspondence_distances = o3d.utility.DoubleVector(max_dis)

        # Initial alignment or source to target transform.
        self.init_source_to_target = o3d.core.Tensor.eye(4, o3d.core.Dtype.Float32)

        # Select the `Estimation Method`, and `Robust Kernel` (for outlier-rejection).
        if method is 'PointToPlane':
            self.find_normal()
            self.estimation = o3d.t.pipelines.registration.TransformationEstimationPointToPlane()
        elif method is 'ColorToColor':
            self.find_normal()
            self.estimation = o3d.t.pipelines.registration.TransformationEstimationForColoredICP()
        elif method is 'PointToPoint':
            self.estimation = o3d.t.pipelines.registration.TransformationEstimationPointToPoint()
        else:
            self.estimation = o3d.t.pipelines.registration.TransformationEstimationPointToPoint()

        # Save iteration wise `fitness`, `inlier_rmse`, etc. to analyse and tune result.
        if print_tag:
            self.callback_after_iteration = lambda loss_log_map : print("Iteration Index: {}, Scale Index: {}, Scale Iteration Index: {}, Fitness: {}, Inlier RMSE: {},".format(
                loss_log_map["iteration_index"].item(),
                loss_log_map["scale_index"].item(),
                loss_log_map["scale_iteration_index"].item(),
                loss_log_map["fitness"].item(),
                loss_log_map["inlier_rmse"].item()))
        else:
            self.callback_after_iteration = None
        
    def find_normal(self):
        self.source.estimate_normals()
        # self.source.orient_normals_consistent_tangent_plane(100)
        
        self.target.estimate_normals()
        # self.target.orient_normals_consistent_tangent_plane(100)

    def draw_registration_result(self,source, target, transformation):
        source_temp = source.clone()
        target_temp = target.clone()

        source_temp.transform(transformation)

        # This is patched version for tutorial rendering.
        # Use `draw` function for you application.
        o3d.visualization.draw_geometries(
            [source_temp.to_legacy(),
            target_temp.to_legacy()])

    def estimate(self,pre_tf = [],show_pcd = False):
        
        if pre_tf != []:
            self.init_source_to_target[:,:] = pre_tf


        registration_ms_icp = o3d.t.pipelines.registration.multi_scale_icp(self.source, self.target, self.voxel_sizes,
                                                self.criteria_list,
                                                self.max_correspondence_distances,
                                                self.init_source_to_target, self.estimation,
                                                self.callback_after_iteration)
        
        if show_pcd:
            self.draw_registration_result(self.source, self.target, registration_ms_icp.transformation)

        return registration_ms_icp.transformation,registration_ms_icp.inlier_rmse


# func
def pick_points(pcd):
    print("")
    print(
        "1) Please pick at least three correspondences using [shift + left click]"
    )
    print("   Press [shift + right click] to undo point picking")
    print("2) Afther picking points, press q for close the window")
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window()
    vis.add_geometry(pcd)
    vis.run()  # user picks points
    vis.destroy_window()
    print("")
    return vis.get_picked_points()

def disBTW2point(pcd):
    PointWS = pick_points(pcd)
    selectpoint = []
    
    for i,x in enumerate(PointWS):
        selectpoint.append(np.asarray(pcd.points)[x])

    vector = np.subtract(selectpoint[0],selectpoint[1])
    # print("Distance : ",np.linalg.norm(vector))
    return np.linalg.norm(vector)

def fixbox(rot,trans,z_offset,x = 0.4,y = 0.6 ,z = 0.1) :
    # Before rotate to canon
    
    fix_box = np.array([
    [-x/2,-y/2,z_offset],
    [-x/2, y/2,z_offset],
    [x/2, y/2,z_offset],
    [x/2,-y/2,z_offset],

    [-x/2,-y/2,z+z_offset],
    [-x/2, y/2,z+z_offset],
    [x/2,-y/2,z+z_offset],
    [x/2, y/2,z+z_offset]
    ])

    fixbox = o3d.geometry.OrientedBoundingBox.create_from_points(o3d.utility.Vector3dVector(fix_box))
    fixbox.rotate(rot,(0,0,0))
    fixbox.translate(np.asarray(trans,dtype=np.float64),relative=True)
    fixbox.color = (0, 0, 0)

    return fixbox 

def Cluster(pcd, Clus_eps=0.01, Clus_min_points=20, Out_nb_neighbors = 20, Out_std_ratio = 1.0, point_upper_limit = 50000, point_lower_limit = 700, obj_size = 0.2):
    pcds = []
    volume = []
    labels = np.array(pcd.cluster_dbscan(eps = Clus_eps, min_points = Clus_min_points, print_progress=False))
    
    max_label = labels.max()
    for i in range(0,max_label+1):
        pcdcen = pcd.select_by_index(np.argwhere(labels==i))
        pcdcen, ind = pcdcen.remove_statistical_outlier(nb_neighbors = Out_nb_neighbors,
                                                    std_ratio = Out_std_ratio)
        print("pcdcen : ",np.asarray(pcdcen.points).shape)
        
        if point_upper_limit >np.asarray(pcdcen.points).shape[0]>point_lower_limit and np.linalg.norm(pcdcen.get_max_bound()-pcdcen.get_min_bound()) < obj_size:
            # o3d.visualization.draw_geometries([pcdcen])
            box = pcdcen.get_oriented_bounding_box()
            volume.append(box.volume())
            pcdcen.estimate_normals()
            pcds.append(pcdcen)
    if volume != [] and pcds != []:
        volume, pcds = zip(*sorted(zip(volume, pcds),reverse=True))
    volume = list(volume)
    pcds = list(pcds)

    return volume,pcds

def coordinates(TFMs,size = 0.05):
    coors = []
    for tf_obj in TFMs:
        coor = o3d.geometry.TriangleMesh.create_coordinate_frame(size,[0,0,0])
        coor.rotate(tf_obj[:3, :3],(0,0,0))
        coor.translate(np.asarray(tf_obj[:3,3],dtype=np.float64),relative=True)
        coors.append(coor)
    return coors

def coordinate(TFM,size = 0.05):
    coor = o3d.geometry.TriangleMesh.create_coordinate_frame(size,[0,0,0])
    coor.rotate(TFM[:3, :3],(0,0,0))
    coor.translate(np.asarray(TFM[:3,3],dtype=np.float64),relative=True)
    return coor

def draw_registration_result(source, target, transformation):
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0.706, 0])
    target_temp.paint_uniform_color([0, 0.651, 0.929])
    source_temp.transform(transformation)
    o3d.visualization.draw_geometries([source_temp, target_temp])

def operation3dto2d(pcd,voxel_size = 0.001):
    point = np.asarray(pcd.points)
    pointz = copy.deepcopy(point)
    pointz[:,2] = 0
    pcd.points = o3d.utility.Vector3dVector(np.array(pointz,dtype = np.float64))
    pcd = pcd.voxel_down_sample(voxel_size)
    return pcd

def delete_selected_point_manual(pcd):
    PointWS = pick_points(pcd)
    return pcd.select_by_index(PointWS, invert=True)

def cameraviews(pcd, camera_points,radius,voxel_size = 0.001):
    Sumpcd = o3d.geometry.PointCloud()

    for camera_point in camera_points:
        _, pt_map = pcd.hidden_point_removal(camera_point, radius)
        pcdCV = pcd.select_by_index(pt_map)
        Sumpcd += pcdCV
    
    Sumpcd = Sumpcd.voxel_down_sample(voxel_size=voxel_size)

    return Sumpcd

def pcdPca(pcd):
    """
    return weight, vector, mean
    """
    mean,cov = pcd.compute_mean_and_covariance()
    w,v = np.linalg.eig(cov)

    v = np.asarray(v).T

    w, v = zip(*sorted(zip(w, v), reverse=True))
    w = w/np.linalg.norm(w)
    return w, v, mean

def o3dTocv2(objs,lookat_point,cam_pos,cam_orien_up_vec,img_width = 640,img_height = 480,BG_RBGA = [1.0,1.0,1.0,1.0],point_size = 1.0,camMatrix = None ,near_plane = 0.03,far_plane = 20.0,show_RealCoor = False):
    render = o3d.visualization.rendering.OffscreenRenderer(img_width, img_height)
    render.scene.set_background(BG_RBGA)  # RGBA
    render.scene.show_axes(show_RealCoor)

    mtl = o3d.visualization.rendering.MaterialRecord()  # or MaterialRecord(), for later versions of Open3D
    mtl.base_color =  [1.0,1.0,1.0,1.0] # RGBA
    mtl.shader = "defaultUnlit"
    mtl.point_size = point_size
    for i,obj in enumerate(objs):
        render.scene.add_geometry(f"obj{i}", obj, mtl)

    if camMatrix is not None:
        render.scene.camera.set_projection(camMatrix, near_plane, far_plane, img_width,img_height)

    center = lookat_point  # look_at target
    eye = cam_pos # camera position
    up = cam_orien_up_vec  # camera orientation
    render.scene.camera.look_at(center, eye, up)

    img_o3d = render.render_to_image()
    return np.array(img_o3d)[:, :, ::-1]
