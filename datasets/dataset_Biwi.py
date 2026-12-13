from torch.utils.data import Dataset
from utils.dataset_utils import *
from config import Config
import numpy as np


class Dataset_BIWI(Dataset):
    def __init__(self, images, poses, config: Config, flip=False, transforms=None):
        super().__init__()
        self.images = np.array(images)
        self.poses = poses
        
        self.images_curr = images
        self.poses_curr = poses
        
        self.config = config
        self.flip = flip
        self.transforms = transforms
    
    def __len__(self):
        return len(self.images)
    
    def reset_sampling(self):
        self.images_curr = self.images
        self.poses_curr = self.poses
    
    def sample_from_db(self, df, random_state=42):
        self.reset_sampling()
        resampled_images = resample_by_error(df, error_col='mae', random_state=random_state)
        index = [int(x.split('/')[-1]) for x in list(resampled_images)]
        
        self.images_curr = np.array(self.images)[index]
        self.poses_curr = np.array(self.poses)[index].tolist()


    def __getitem__(self, index):
        image = self.images_curr[index]
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        pose_params = self.poses_curr[index]
        yaw, pitch, roll = pose_params[0], pose_params[1], pose_params[2]
        
        if self.flip:
            image, yaw, pitch, roll = random_horizontal_flip(image, yaw, pitch, roll, p=0.5)

        # Ref: SemiUHPE-> Dataset_300WLP
        while abs(pitch) > 180: pitch = pitch - pitch/abs(pitch)*360
        while abs(yaw) > 180: yaw = yaw - yaw/abs(yaw)*360
        while abs(roll) > 180: roll = roll - roll/abs(roll)*360
        pitch = np.clip(pitch, -self.config.rotation_limit, self.config.rotation_limit)
        yaw = np.clip(yaw, -self.config.rotation_limit, self.config.rotation_limit)
        roll = np.clip(roll, -self.config.rotation_limit, self.config.rotation_limit)
        rotation_params = yaw, pitch, roll

        rot_R = get_R(pitch, yaw, roll, degrees=True)
        
        image_t = image
        if self.transforms is not None:
            image_t = self.transforms(image)
        
        # Rotation params (pitch, yaw, roll) are in degrees 
        return image_t, rot_R.reshape(-1), (rotation_params, torch.empty(1), torch.empty(1), image, f'Biwi/{index}')