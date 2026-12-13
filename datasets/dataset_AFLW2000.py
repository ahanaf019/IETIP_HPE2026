from torch.utils.data import Dataset
from utils.dataset_utils import *
from config import Config
import numpy as np


class Dataset_AFLW2000(Dataset):
    def __init__(self, image_paths, annot_mat_paths, config: Config, transforms=None):
        super().__init__()
        self.image_paths = image_paths
        self.annot_mat_paths = annot_mat_paths
        self.config = config
        self.transforms = transforms
        self.image_paths, self.annot_mat_paths = self.filter_by_rotation_limit()
        print(f'Before Filtering: {len(image_paths)}, After Filtering: {len(self.image_paths)}')
    
    def __len__(self):
        return len(self.image_paths)


    def __getitem__(self, index):
        image = read_image(self.image_paths[index])
        image, original_size = resize_image(image, None)

        pose_params, landmarks = get_params_from_mat(self.annot_mat_paths[index], degrees=True)
        yaw, pitch, roll = pose_params[0], pose_params[1], pose_params[2]
        translation_params = pose_params[3] / original_size[0] * self.config.image_size, pose_params[4] / original_size[1] * self.config.image_size, pose_params[5]
        scale_param = pose_params[6]


        # Ref: SemiUHPE-> Dataset_300WLP
        while abs(pitch) > 180: pitch = pitch - pitch/abs(pitch)*360
        while abs(yaw) > 180: yaw = yaw - yaw/abs(yaw)*360
        while abs(roll) > 180: roll = roll - roll/abs(roll)*360
        pitch = np.clip(pitch, -self.config.rotation_limit, self.config.rotation_limit)
        yaw = np.clip(yaw, -self.config.rotation_limit, self.config.rotation_limit)
        roll = np.clip(roll, -self.config.rotation_limit, self.config.rotation_limit)
        rotation_params = yaw, pitch, roll

        rot_R = get_R(pitch, yaw, roll, degrees=True)
        
        if self.config.crop_face:
            image = crop_face(image, landmarks, flipped=False, eval=True)
            size = self.config.get_size_to_resize()
            image = cv2.resize(image, (size, size))

        image_t = image
        if self.transforms is not None:
            image_t = self.transforms(image)
        
        # Rotation params (pitch, yaw, roll) are in degrees 
        return image_t, rot_R.reshape(-1), (rotation_params, translation_params, scale_param, image, self.image_paths[index])

    @staticmethod
    def normalize_angle(angle):
        """Normalize angle to [-180, 180] range."""
        while abs(angle) > 180:
            angle = angle - np.sign(angle) * 360
        return angle

    def filter_by_rotation_limit(self):
        """
        Filters out samples whose yaw/pitch/roll angles fall outside
        [-rotation_limit, rotation_limit].

        Args:
            image_paths (list[str]): list of image file paths
            annot_mat_paths (list[str]): list of .mat annotation paths
            rotation_limit (float): allowed rotation limit in degrees
        
        Returns:
            filtered_image_paths, filtered_annot_paths
        """
        assert len(self.image_paths) == len(self.annot_mat_paths)
        
        kept_images = []
        kept_annots = []

        for img_path, mat_path in zip(self.image_paths, self.annot_mat_paths):
            pose_params, landmarks = get_params_from_mat(mat_path, degrees=True)
            yaw, pitch, roll = pose_params[0], pose_params[1], pose_params[2]
            
            # Normalize angles identically to Dataset_AFLW2000
            yaw = self.normalize_angle(yaw)
            pitch = self.normalize_angle(pitch)
            roll = self.normalize_angle(roll)

            if (
                abs(yaw) <= self.config.rotation_limit and
                abs(pitch) <= self.config.rotation_limit and
                abs(roll) <= self.config.rotation_limit
            ):
                kept_images.append(img_path)
                kept_annots.append(mat_path)
        return kept_images, kept_annots
    