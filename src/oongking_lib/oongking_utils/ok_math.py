import numpy as np

R2D = 180/np.pi
D2R = np.pi/180

# Math
def normalvector(base, cross1, cross2):
    vector1 = np.asarray(np.subtract(cross1,base),dtype = np.float64)
    vector2 = np.asarray(np.subtract(cross2,base),dtype = np.float64)
    normalVec = np.cross(vector1,vector2)
    UNormalVec = normalVec/np.linalg.norm(normalVec)
    print("Normal : ",UNormalVec)
    return UNormalVec

def rot2tfm(rot):
	tfm = np.eye(4)
	tfm[:3,:3] = rot
	return [tfm]

def Rx(theta):
	theta = np.radians(theta)
	return np.matrix([[ 1, 0           , 0           ],
                   [ 0, np.cos(theta),-np.sin(theta)],
                   [ 0, np.sin(theta), np.cos(theta)]])
  
def Ry(theta):
	theta = np.radians(theta)
	return np.matrix([[ np.cos(theta), 0, np.sin(theta)],
                   [ 0           , 1, 0           ],
                   [-np.sin(theta), 0, np.cos(theta)]])
  
def Rz(theta):
	theta = np.radians(theta)
	return np.matrix([[ np.cos(theta), -np.sin(theta), 0 ],
                   [ np.sin(theta), np.cos(theta) , 0 ],
                   [ 0           , 0            , 1 ]])

def TRx(theta):
	theta = np.radians(theta)
	return np.matrix([[ 1, 0           , 0           ,0],
                   [ 0, np.cos(theta),-np.sin(theta),0],
                   [ 0, np.sin(theta), np.cos(theta),0],
                   [ 0,         0,      0,      1]])
  
def TRy(theta):
	theta = np.radians(theta)
	return np.matrix([[ np.cos(theta), 0, np.sin(theta),0],
                   [ 0           , 1, 0           ,0],
                   [-np.sin(theta), 0, np.cos(theta),0],
                   [ 0,         0,      0,      1]])
  
def TRz(theta):
	theta = np.radians(theta)
	return np.matrix([[ np.cos(theta), -np.sin(theta), 0 ,0],
                   [ np.sin(theta), np.cos(theta) , 0 ,0],
                   [ 0           , 0            , 1 ,0],
                   [ 0,         0,      0,      1]])

def Tfm(pos,rot):
	tfm = np.eye(4)
	tfm[:3,:3] = rot
	tfm[:3,3] = pos
	return tfm
	
def rotation_matrix_from_vectors(vec1, vec2):
    """ Find the rotation matrix that aligns vec1 to vec2
    :param vec1: A 3d "source" vector
    :param vec2: A 3d "destination" vector
    :return mat: A transform matrix (3x3) which when applied to vec1, aligns it with vec2.
    """
    a = (vec1 / np.linalg.norm(vec1)).reshape(3)
    b = (vec2 / np.linalg.norm(vec2)).reshape(3)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)
    kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    rotation_matrix = np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2))
    angle = np.arccos(c)
    return rotation_matrix,angle

def rotation_coor2coor(source_coor, target_coor):
    """ Find the rotation matrix that aligns source_coor to target_coor
    :param source_coor: A 3d "source" vector
    :param target_coor: A 3d "destination" vector
    :return mat: A transform matrix (3x3) which when applied to source_coor, aligns it with target_coor.
    """
    U, _, Vt = np.linalg.svd(np.dot(target_coor, source_coor.T))
    rot = np.dot(U, Vt)
    return rot

def circle_fiting(points):

    x = points[:,0].T 
    y = points[:,1].T
    xy = points[:,:2]

    B = np.power(np.linalg.norm(xy,axis=1),2).T
    A = np.array([x*2, y*2,np.ones(x.shape[0])]).T

    ans = np.linalg.lstsq(A,B, rcond=None)[0][:3]
    r = np.sqrt(ans[2]+np.power(ans[0],2)+np.power(ans[1],2))

    return ans[:2],r # [x,y],radius

def linePlaneIntersection(pOrigin, pNormal, rayDir):
    d = np.dot(pOrigin, pNormal) / np.dot(rayDir, pNormal)
    return rayDir * d # Vector to plane

def pointPca(pos):
    """ PCA for the eigen vector of the point direction """
    posforxy = np.asarray(pos)
    posxy = posforxy.T

    cov = np.cov(posxy)

    w, v = np.linalg.eig(cov)
    v = np.asarray(v).transpose()
    w, v = zip(*sorted(zip(w, v), reverse=False))
    return w,v

def sort_points_clockwise(pts):
    # Calculate centroid
    centroid = np.mean(pts, axis=0)

    # Calculate angles
    angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])

    # Sort points based on angles
    sorted_indices = np.argsort(angles)
    sorted_pts = pts[sorted_indices]

    return sorted_pts

def get_first_text_unique(arr):
    num = len(arr)
    index_tags = [i for i in range(num)]

    for i,text in enumerate(arr):
        for round,j in enumerate(range(i+1,num)):
            overlap = (text == arr[j])

            if not overlap:
                pass
            else:
                index_tags[j] = index_tags[i]

    pick_index = []
    seen_index = []
    for i,index in enumerate(index_tags):
        if index not in seen_index:
            pick_index.append(i)
            seen_index.append(index)

    pick_index = np.unique(pick_index)
 
    return np.asarray(arr)[pick_index].tolist()

def depth_to_3d(point, depth, cam_matrix):
    x0, y0 = point
    x = (x0 - cam_matrix[0, 2]) * depth / cam_matrix[0, 0]
    y = (y0 - cam_matrix[1, 2]) * depth / cam_matrix[1, 1]
    z = depth
    return [x,y,z]