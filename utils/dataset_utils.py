import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
import torch
import math
import pandas as pd
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R


# arxiv2017.08 (Cutout) Improved Regularization of Convolutional Neural Networks with Cutout
# https://github.com/uoguelph-mlrg/Cutout
def random_cutout_tensor(image, mask_holes_num=3, normal=False):
    N, C, H, W = image.shape
    device = image.device

    if not normal:
        center_x = torch.randint(20, W - 20, (N, mask_holes_num), device=device)
        center_y = torch.randint(20, H - 20, (N, mask_holes_num), device=device)
    else:
        center_x = torch.normal(
            mean=W / 2,
            std=W / 6,
            size=(N, mask_holes_num),
            device=device
        ).long()

        center_y = torch.normal(
            mean=H / 2,
            std=H / 6,
            size=(N, mask_holes_num),
            device=device
        ).long()

    size = torch.randint(
        10, 20,
        (N, mask_holes_num, 2),
        device=device
    )

    x0 = (center_x - size[..., 0]).clamp(0, W)
    x1 = (center_x + size[..., 0]).clamp(0, W)

    y0 = (center_y - size[..., 1]).clamp(0, H)
    y1 = (center_y + size[..., 1]).clamp(0, H)

    # Create mask
    yy = torch.arange(H, device=device).view(1, 1, H, 1)
    xx = torch.arange(W, device=device).view(1, 1, 1, W)

    hole_mask = (
        (yy >= y0[..., None, None]) &
        (yy <  y1[..., None, None]) &
        (xx >= x0[..., None, None]) &
        (xx <  x1[..., None, None])
    )

    hole_mask = hole_mask.any(dim=1)  # (N, H, W)

    image = image * (~hole_mask).unsqueeze(1)

    return image



# Reference: SemiUHPE
def crop_face(image, pt2d, flipped=False, eval=True):
    img_h, img_w, _ = image.shape
    
    if flipped: 
        pt2d[0, :] = img_w - pt2d[0, :]

    pt2d_x, pt2d_y = pt2d[0,:], pt2d[1,:]
    pt2d_idx, pt2d_idy = pt2d_x>0.0, pt2d_y>0.0  # remove negative value.
    pt2d_id = pt2d_idx
    if sum(pt2d_idx) > sum(pt2d_idy):
        pt2d_id = pt2d_idy
    pt2d_x = pt2d_x[pt2d_id]
    pt2d_y = pt2d_y[pt2d_id]

    # Crop the face loosely
    x_min = int(min(pt2d_x))
    x_max = int(max(pt2d_x))
    y_min = int(min(pt2d_y))
    y_max = int(max(pt2d_y))

    h = y_max-y_min
    w = x_max-x_min
    h = w = max(h, w)  # hint 1: we want get a squared face bbox <<<------
    # h = w = (h + w)/2.0  # hint 1: we want get a squared face bbox <<<------

    # padding head or face (Following the FSA-Net which sets ad = 0.6)

    ad = 0.2 if eval else np.random.random_sample() * 0.2 + 0.2
    new_x_min = max(int(x_min - ad * w), 0)
    new_x_max = min(int(x_max + ad * w), img_w - 1)
    new_y_min = max(int(y_min - ad * h * 2), 0)  # hint 2: give more area above the top face <<<------
    new_y_max = min(int(y_max + ad * h), img_h - 1)

    left, top, right, bottom = new_x_min, new_y_min, new_x_max, new_y_max
    # bbox = [left, top, right, bottom]  # drawback 1: get an affine transformed face image <<<------

    # hint 3: we do not want to change the face shape very much <<<------
    temph, tempw = bottom - top, right - left
    if temph > tempw:
        pad_top, pad_bottom, pad_left, pad_right = 0, 0, int((temph-tempw)/2), int((temph-tempw)/2)
    else:
        pad_top, pad_bottom, pad_left, pad_right = int((tempw-temph)/2), int((tempw-temph)/2), 0, 0   

    if left-pad_left < 0: new_x_min, new_left = 0, abs(left-pad_left)
    else: new_x_min, new_left = left-pad_left, 0

    if top-pad_top < 0: new_y_min, new_top = 0, abs(top-pad_top)
    else: new_y_min, new_top = top-pad_top, 0

    if right+pad_right > img_w-1: new_x_max, new_right = img_w-1, right+pad_right-img_w+1
    else: new_x_max, new_right = right+pad_right, 0

    if bottom+pad_bottom > img_h-1: new_y_max, new_bottom = img_h-1, bottom+pad_bottom-img_h+1
    else: new_y_max, new_bottom = bottom+pad_bottom, 0

    img_crop = image[new_y_min:new_y_max, new_x_min:new_x_max]
    img_padded = cv2.copyMakeBorder(
        img_crop,
        top=new_top,
        bottom=new_bottom,
        left=new_left,
        right=new_right,
        borderType=cv2.BORDER_CONSTANT,
        value=[0, 0, 0]  # Black padding
    )
    # print(img_padded.shape, img_crop.shape, image.shape)
    return img_padded


def batch_torch_A_to_R(A):
    A = A.cpu()
    A = A.reshape(-1, 3, 3)
    U, S, V = torch.svd(A)
    with torch.no_grad():  # sign can only change if the 3rd component of the svd is 0, then the sign does not matter
        s3sign = torch.det(torch.matmul(U, V.transpose(1, 2)))
    U = torch.cat((U[:, :, :2], U[:, :, 2:] * s3sign[:, None][:, None]), -1)
    R = torch.matmul(U, V.transpose(1, 2))
    R = R.cuda()
    return R


def random_cutmix_tensor(image: torch.Tensor, mask_holes_num=3, normal=False):
    N, C, width, height = image.shape
    dev = image.device

    if not normal:
        center_x = torch.randint(20, width  - 20, (N, mask_holes_num), device=dev)
        center_y = torch.randint(20, height - 20, (N, mask_holes_num), device=dev)
    else:
        img_cx, sigma_x = width  / 2.0, width  / 6.0
        img_cy, sigma_y = height / 2.0, height / 6.0
        center_x = torch.normal(img_cx, sigma_x, size=(N, mask_holes_num), device=dev).long()
        center_y = torch.normal(img_cy, sigma_y, size=(N, mask_holes_num), device=dev).long()

    size = torch.randint(10, 20, (N, mask_holes_num, 2), device=dev)

    x0 = (center_x - size[..., 0]).clamp(0, width)
    y0 = (center_y - size[..., 1]).clamp(0, height)
    x1 = (center_x + size[..., 0]).clamp(0, width)
    y1 = (center_y + size[..., 1]).clamp(0, height)

    # Build a single (N, H, W) boolean mask — no Python loops
    xs = torch.arange(width,  device=dev).view(1, 1, 1, width)   # (1, 1, 1, W)
    ys = torch.arange(height, device=dev).view(1, 1, height, 1)  # (1, 1, H, 1)

    # (N, holes, H, W) — True inside any hole for each sample
    in_hole = (
        (xs >= x0.view(N, mask_holes_num, 1, 1)) &
        (xs <  x1.view(N, mask_holes_num, 1, 1)) &
        (ys >= y0.view(N, mask_holes_num, 1, 1)) &
        (ys <  y1.view(N, mask_holes_num, 1, 1))
    ).any(dim=1)  # (N, H, W)

    rand_index  = torch.randperm(N, device=dev)
    image_rand  = image[rand_index]

    # Single vectorized write — replaces all 384 loop iterations
    mask = in_hole.unsqueeze(1)  # (N, 1, H, W) — broadcast over C
    image = torch.where(mask, image_rand, image)
    return image


def read_image(path:str):
    image = cv2.imread(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image

def resize_image(image, size:int|None=None):
    original_size = image.shape[:2]
    if size is not None:
        image = cv2.resize(image, (size, size))
    return image, original_size


# random horizontal flip (remember to flip yaw sign),
def random_horizontal_flip(image, yaw, pitch, roll, p: float = 0.5):
    if np.random.rand() < p:
        image = np.fliplr(image).copy()
        yaw = -yaw
        pitch = pitch
        roll = -roll
    return image, yaw, pitch, roll


def random_rotate_image(image, yaw, pitch, roll, max_angle: float, p: float = 0.5):
    pass


# Return order: yaw, pitch, roll
def get_params_from_mat(mat_path, degrees=True):
    data = loadmat(mat_path)
    pose_para = data['Pose_Para'][0]
    landmarks = data['pt2d']
    
    pitch = pose_para[0]    # pitch
    yaw = pose_para[1]      # yaw
    roll = pose_para[2]     # roll
    t3dx = pose_para[3]     # translation x in 3D
    t3dy = pose_para[4]     # translation y in 3D
    t3dz = pose_para[5]     # translation z in 3D
    f = pose_para[6]        # scale
    
    if degrees:
        yaw = yaw * 180 / np.pi
        pitch = pitch * 180 / np.pi
        roll = roll * 180 / np.pi
    return np.array([yaw, pitch, roll, t3dx, t3dy, t3dz, f]), landmarks


# Source: 6DRepNet
def get_R(x, y, z, degrees=True):
    ''' Get rotation matrix from three rotation angles (radians). right-handed.
    Args:
        angles: [3,]. x, y, z angles
    Returns:
        R: [3, 3]. rotation matrix.
    '''
    if degrees:
        x = torch.deg2rad(torch.tensor(x))
        y = torch.deg2rad(torch.tensor(y))
        z = torch.deg2rad(torch.tensor(z))

    # x
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(x), -np.sin(x)],
                   [0, np.sin(x), np.cos(x)]])
    # y
    Ry = np.array([[np.cos(y), 0, np.sin(y)],
                   [0, 1, 0],
                   [-np.sin(y), 0, np.cos(y)]])
    # z
    Rz = np.array([[np.cos(z), -np.sin(z), 0],
                   [np.sin(z), np.cos(z), 0],
                   [0, 0, 1]])

    R = Rz.dot(Ry.dot(Rx))
    return R

def get_R_batch(angles, degrees=True):
    """
    Get batched rotation matrices from a batch of rotation angles (x, y, z).
    
    Args:
        angles: [B, 3] tensor. Each row is [x, y, z].
        degrees: bool. If True, angles are in degrees and converted to radians.
    
    Returns:
        R: [B, 3, 3] tensor. Batched rotation matrices.
    """
    if degrees:
        angles = torch.deg2rad(angles)
    
    x, y, z = angles[:, 0], angles[:, 1], angles[:, 2]  # each [B,]

    # Rotation matrices around x-axis
    Rx = torch.zeros((angles.shape[0], 3, 3), dtype=angles.dtype, device=angles.device)
    Rx[:, 0, 0] = 1
    Rx[:, 1, 1] = torch.cos(x)
    Rx[:, 1, 2] = -torch.sin(x)
    Rx[:, 2, 1] = torch.sin(x)
    Rx[:, 2, 2] = torch.cos(x)

    # Rotation matrices around y-axis
    Ry = torch.zeros((angles.shape[0], 3, 3), dtype=angles.dtype, device=angles.device)
    Ry[:, 0, 0] = torch.cos(y)
    Ry[:, 0, 2] = torch.sin(y)
    Ry[:, 1, 1] = 1
    Ry[:, 2, 0] = -torch.sin(y)
    Ry[:, 2, 2] = torch.cos(y)

    # Rotation matrices around z-axis
    Rz = torch.zeros((angles.shape[0], 3, 3), dtype=angles.dtype, device=angles.device)
    Rz[:, 0, 0] = torch.cos(z)
    Rz[:, 0, 1] = -torch.sin(z)
    Rz[:, 1, 0] = torch.sin(z)
    Rz[:, 1, 1] = torch.cos(z)
    Rz[:, 2, 2] = 1

    # Combined rotation: R = Rz * Ry * Rx
    R = torch.bmm(Rz, torch.bmm(Ry, Rx))
    return R



#input batch*4*4 or batch*3*3
#output torch batch*3 x, y, z in radiant
#the rotation is in the sequence of x,y,z
# https://learnopencv.com/rotation-matrix-to-euler-angles/
def compute_euler_angles_from_rotation_matrices(rotation_matrices, full_range=False, use_gpu=True, gpu_id=0, return_in_degrees=False):
    batch = rotation_matrices.shape[0]
    R = rotation_matrices
    sy = torch.sqrt(R[:,0,0]*R[:,0,0]+R[:,1,0]*R[:,1,0])
    singular = sy<1e-6
    singular = singular.float()
    
    '''2023.01.15'''
    for i in range(len(sy)):  # expand y (yaw angle) range into (-180, 180)
        if R[i,0,0] < 0 and full_range:
            sy[i] = -sy[i]
    
    x=torch.atan2(R[:,2,1], R[:,2,2])
    y=torch.atan2(-R[:,2,0], sy)  # sy > 0, so y (yaw angle) is always in range (-90, 90)
    z=torch.atan2(R[:,1,0],R[:,0,0])
    
    xs=torch.atan2(-R[:,1,2], R[:,1,1])
    ys=torch.atan2(-R[:,2,0], sy)  # sy > 0, so y (yaw angle) is always in range (-90, 90)
    zs=R[:,1,0]*0
        
    if use_gpu:
        out_euler=torch.autograd.Variable(torch.zeros(batch,3).cuda(gpu_id))
    else:
        out_euler=torch.autograd.Variable(torch.zeros(batch,3))  
    out_euler[:,0]=x*(1-singular)+xs*singular
    out_euler[:,1]=y*(1-singular)+ys*singular
    out_euler[:,2]=z*(1-singular)+zs*singular

    if return_in_degrees:
        out_euler = torch.rad2deg(out_euler)
    return out_euler


# Reference: 6DRepNet
#poses batch*6
#poses
@torch.autocast(device_type="cuda", enabled=False)
def compute_rotation_matrix_from_ortho6d(poses: torch.Tensor):
    poses = poses.float()
    x_raw = poses[:,0:3] #batch*3
    y_raw = poses[:,3:6] #batch*3

    # x = normalize_vector(x_raw) #batch*3
    x = F.normalize(x_raw, p=2, dim=1, eps=1e-8)
    z = cross_product(x,y_raw) #batch*3
    # z = normalize_vector(z) #batch*3
    z = F.normalize(z, p=2, dim=1, eps=1e-8)
    y = cross_product(z,x) #batch*3

    x = x.view(-1,3,1)
    y = y.view(-1,3,1)
    z = z.view(-1,3,1)
    matrix = torch.cat((x,y,z), 2) #batch*3*3
    return matrix


# Reference: 6DRepNet
# batch*n
def normalize_vector(v):
    batch = v.shape[0]
    v_mag = torch.sqrt(v.pow(2).sum(1))# batch
    gpu = v_mag.get_device()
    if gpu < 0:
        eps = torch.autograd.Variable(torch.FloatTensor([1e-8])).to(torch.device('cpu'))
    else:
        eps = torch.autograd.Variable(torch.FloatTensor([1e-8])).to(torch.device('cuda:%d' % gpu))
    v_mag = torch.max(v_mag, eps)
    v_mag = v_mag.view(batch,1).expand(batch,v.shape[1])
    v = v/v_mag
    return v


# Reference: 6DRepNet
# u, v batch*n
def cross_product(u, v):
    batch = u.shape[0]
    #print (u.shape)
    #print (v.shape)
    i = u[:,1]*v[:,2] - u[:,2]*v[:,1]
    j = u[:,2]*v[:,0] - u[:,0]*v[:,2]
    k = u[:,0]*v[:,1] - u[:,1]*v[:,0]
        
    out = torch.cat((i.view(batch,1), j.view(batch,1), k.view(batch,1)),1) #batch*3
        
    return out


def balance_bins_exact(data_array, bins, target=100, seed=42):
    np.random.seed(seed)

    bin_ids = np.digitize(data_array, bins) - 1
    indices = np.arange(len(data_array))

    balanced_indices = []

    for b in np.unique(bin_ids):
        bin_mask = bin_ids == b
        bin_indices = indices[bin_mask]

        if len(bin_indices) > target:
            # Randomly downsample
            selected = np.random.choice(
                bin_indices,
                target,
                replace=False
            )

        elif len(bin_indices) < target:
            # Oversample with replacement
            extra = np.random.choice(
                bin_indices,
                target - len(bin_indices),
                replace=True
            )
            selected = np.concatenate([bin_indices, extra])

        else:
            selected = bin_indices

        balanced_indices.extend(selected)

    return np.array(balanced_indices)



def plot_hist_with_counts(
    ax, data, bins, title, xlabel,
    ylabel=None,
    threshold_colors=True,
):
    counts, edges, patches = ax.hist(
        data, bins=bins, edgecolor='black'
    )

    # optional threshold-based coloring
    if threshold_colors:
        for count, patch in zip(counts, patches):
            if count < 25:
                patch.set_facecolor('red')
            elif count < 100:
                patch.set_facecolor('pink')

    ax.set_yscale('log')

    # horizontal reference lines
    y_lines = [10, 25, 100, 500, 1000]
    for y in y_lines:
        ax.axhline(
            y=y,
            color='gray',
            linestyle='--',
            linewidth=0.8,
            alpha=0.6
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    # annotate counts
    for count, patch in zip(counts, patches):
        if count > 0:
            x = patch.get_x() + patch.get_width() / 2
            y = count
            ax.text(
                x, y,
                f'{int(count)}',
                ha='center',
                va='bottom',
                fontsize=7,
                rotation=90
            )


def resample_by_error(
    df,
    error_col="mae",
    high_q=0.85,
    mid_q=0.50,
    high_ratio=0.3,
    mid_ratio=0.2,
    low_ratio=0.2,
    random_state=42
):
    """
    Resample dataframe by error quantiles.

    Parameters
    ----------
    df : pandas.DataFrame
    error_col : str
        Column containing error values
    high_q : float
        Quantile threshold for highest errors
    mid_q : float
        Quantile threshold for middle errors
    high_ratio : float
        Desired proportion of high-error samples
    mid_ratio : float
        Desired proportion of mid-error samples
    low_ratio : float
        Desired proportion of low-error samples
    random_state : int
        Random seed for reproducibility
    """

    total_samples = len(df)

    # Compute quantiles
    high_thresh = df[error_col].quantile(high_q)
    mid_thresh = df[error_col].quantile(mid_q)

    # Split groups
    high = df[df[error_col] >= high_thresh]
    mid = df[(df[error_col] >= mid_thresh) & (df[error_col] < high_thresh)]
    low = df[df[error_col] < mid_thresh]

    # Target counts
    high_n = int(total_samples * high_ratio)
    mid_n = int(total_samples * mid_ratio)
    low_n = total_samples - high_n - mid_n

    # Sample (oversample if needed)
    high_sampled = high.sample(n=high_n, replace=True, random_state=random_state)
    mid_sampled = mid.sample(n=mid_n, replace=True, random_state=random_state)
    low_sampled = low.sample(n=low_n, replace=True, random_state=random_state)

    # Combine
    resampled_df = pd.concat([df, high_sampled, mid_sampled]).sample(
        frac=1, random_state=random_state
    ).reset_index(drop=True)

    return resampled_df['image_path'].tolist()