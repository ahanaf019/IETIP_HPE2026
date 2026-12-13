from torch.utils.data import Dataset
from utils.dataset_utils import *
from config import Config
import numpy as np
from pathlib import Path
from scipy.io import loadmat

class Dataset_300WLP(Dataset):
    def __init__(self, image_paths, annot_mat_paths, config: Config, transforms=None):
        super().__init__()
        # DO NOT CHANGE
        self.image_paths = image_paths
        self.annot_mat_paths = annot_mat_paths
        # Will change with sampling
        self.image_paths_curr = image_paths
        self.annot_mat_paths_curr = annot_mat_paths
        self.config = config
        self.transforms = transforms
    
    def __len__(self):
        return len(self.image_paths_curr)
        
        
    def __getitem__(self, index):
        image = read_image(self.image_paths_curr[index])
        image, original_size = resize_image(image, None)

        # Landmarks in the label files of 300W-LP are not correct for the synthetic images. Use labels in the 'landmarks' folder instead.
        pose_params, _ = get_params_from_mat(self.annot_mat_paths_curr[index], degrees=True)
        yaw, pitch, roll = pose_params[0], pose_params[1], pose_params[2]
        translation_params = pose_params[3] / original_size[0] * self.config.image_size, pose_params[4] / original_size[1] * self.config.image_size, pose_params[5]
        scale_param = pose_params[6]
        # image = crop_from_landmarks_naive(image, landmarks, margin=0.50, target_size=240)
        
        # Ref: SemiUHPE-> Dataset_300WLP
        while abs(yaw) > 180: yaw = yaw - yaw/abs(yaw)*360
        while abs(pitch) > 180: pitch = pitch - pitch/abs(pitch)*360
        while abs(roll) > 180: roll = roll - roll/abs(roll)*360
        
        if self.config.use_label_noise:
            yaw = self.add_label_noise(yaw, std=0.25)
            pitch = self.add_label_noise(pitch, std=0.25)
            roll = self.add_label_noise(roll, std=0.25)
            
        # yaw = np.clip(yaw, -self.config.rotation_limit, self.config.rotation_limit)
        # pitch = np.clip(pitch, -self.config.rotation_limit, self.config.rotation_limit)
        # roll = np.clip(roll, -self.config.rotation_limit, self.config.rotation_limit)

        if self.config.crop_face:
            flip = True if '_Flip' in self.annot_mat_paths_curr[index] else False
            _landmark_path = self.annot_mat_paths_curr[index][:-4] + "_pts.mat"
            _landmark_path = _landmark_path.replace("300W_LP", "300W_LP/landmarks")
            _landmark_path = _landmark_path.replace("_Flip", "")
            landmarks = loadmat(_landmark_path)['pts_2d']  # array shape [68, 2]
            pt2d = landmarks.T  # shape [68, 2] --> [2, 68]

            image = crop_face(image, pt2d, flipped=flip, eval=False)
            size = self.config.get_size_to_resize()
            image = cv2.resize(image, (size, size))

        image_t = image
        if self.transforms is not None:
            # image_t, yaw, pitch, roll = random_horizontal_flip(image_t, yaw, pitch, roll, p=0.5)
            # image_t, yaw, pitch, roll = random_rotate_image(image_t, yaw, pitch, roll, max_angle=15, p=0.8)
            image_t = self.transforms(image_t)
        # print(image_t.shape)
        rotation_params = yaw, pitch, roll
        rot_R = get_R(pitch, yaw, roll, degrees=True)
        # Rotation params (pitch, yaw, roll) are in degrees 

        return image_t, rot_R.reshape(-1), (rotation_params, translation_params, scale_param, image, self.image_paths_curr[index])


    @staticmethod
    def add_label_noise(labels, std=2.0):
        noise = np.random.randn(*labels.shape) * std
        noisy_labels = labels + noise
        return noisy_labels



