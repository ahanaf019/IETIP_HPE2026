from config import Config
from glob import glob
from datasets.dataset_300WLP import Dataset_300WLP
from datasets.dataset_AFLW2000 import Dataset_AFLW2000
from datasets.dataset_Biwi import Dataset_BIWI
from torch.utils.data import DataLoader
from torchvision import transforms
import albumentations as A
import numpy as np
from PIL import Image
from scipy.io import loadmat
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from utils.dataset_utils import balance_bins_exact, plot_hist_with_counts, random_horizontal_flip
from sklearn.model_selection import train_test_split
from pathlib import Path

def apply_albumentations_augmentation(image, transform):
    transformed = transform(image=np.array(image))['image']
    return Image.fromarray(transformed)


def get_train_transforms(config: Config):
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(config.get_size_to_resize()),
        # transforms.CenterCrop(config.image_size),
        transforms.RandomResizedCrop(size=(config.image_size, config.image_size), scale=(0.65, 1.5), ratio=(1., 1.)),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.85,1.15)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.RandomGrayscale(p=0.2),
        # transforms.RandomInvert(p=0.1),
        transforms.Lambda(lambda image: apply_albumentations_augmentation(image, A.Downscale(scale_range=[0.25, 0.75], p=0.2))),
        transforms.Lambda(lambda image: apply_albumentations_augmentation(image, A.GaussNoise(std_range=(0, 0.2), p=0.2))),
        transforms.Lambda(lambda image: apply_albumentations_augmentation(image, A.CLAHE(p=0.5))),
        transforms.Lambda(lambda image: apply_albumentations_augmentation(image, A.MotionBlur(blur_limit=(3, 7), angle_range=(0, 360), p=0.1))),
        transforms.RandomPosterize(bits=4, p=0.1),
        transforms.Lambda(lambda image: apply_albumentations_augmentation(image, A.CoarseDropout(num_holes_range=(1, 4), p=0.5, hole_height_range=(0.05, 0.2), hole_width_range=(0.05, 0.2)))),
        transforms.ToTensor(),
        # transforms.RandomErasing(p=0.3),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def get_strong_transforms(config: Config):
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(config.get_size_to_resize()),
        transforms.RandomResizedCrop(size=(config.image_size, config.image_size), scale=(0.65, 1.5), ratio=(1., 1.)),
        # transforms.CenterCrop(config.image_size),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.RandomGrayscale(p=0.2),
        # transforms.RandomInvert(p=0.1),
        transforms.Lambda(lambda image: apply_albumentations_augmentation(image, A.Downscale(scale_range=[0.25, 0.75], p=0.2))),
        transforms.Lambda(lambda image: apply_albumentations_augmentation(image, A.GaussNoise(std_range=(0, 0.2), p=0.2))),
        transforms.Lambda(lambda image: apply_albumentations_augmentation(image, A.CLAHE(p=0.5))),
        transforms.Lambda(lambda image: apply_albumentations_augmentation(image, A.MotionBlur(blur_limit=(3, 7), angle_range=(0, 360), p=0.1))),
        transforms.RandomPosterize(bits=4, p=0.1),
        transforms.Lambda(lambda image: apply_albumentations_augmentation(image, A.CoarseDropout(num_holes_range=(1, 5), p=0.5, hole_height_range=(0.1, 0.2), hole_width_range=(0.1, 0.2)))),
        transforms.ToTensor(),
        # transforms.RandomErasing(p=0.3),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

def get_weak_transforms(config: Config):
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(config.get_size_to_resize()),
        transforms.RandomResizedCrop(size=(config.image_size, config.image_size), scale=(0.8, 1.25), ratio=(1., 1.)),
        # transforms.CenterCrop(config.image_size),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_test_transforms(config: Config):
    return  transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(config.get_size_to_resize()),
        transforms.CenterCrop(config.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])



def create_300WLP_dataset(config: Config):
    folders = ['AFW', 'HELEN', 'IBUG', 'LFPW']
    flip_folders = [ x + '_Flip' for x in folders]
    folders += flip_folders

    image_paths_list = []
    annot_mats_list = []
    for folder in folders:
        image_paths_list += sorted(glob(f'{config.db_dir}/300W_LP/{folder}/*.jpg'))
        annot_mats_list += sorted(glob(f'{config.db_dir}/300W_LP/{folder}/*.mat'))
    print(f'Total Images: {len(image_paths_list)}, Total Annots: {len(annot_mats_list)}')
    print(f'300W-LP:: Total Images After: {len(image_paths_list)}, Total Annots: {len(annot_mats_list)}')
        
    
    dataset = Dataset_300WLP(
        image_paths=image_paths_list[:],
        annot_mat_paths=annot_mats_list[:],
        config=config,
        transforms=get_train_transforms(config),
    )
    loader = DataLoader(
        dataset=dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.db_worker_count,
        # prefetch_factor=4
    )
    return loader


def create_AFLW2000_dataset(config: Config, dataset_subdir="AFLW2000"):
    image_paths_list = sorted(glob(f'{config.db_dir}/{dataset_subdir}/*.jpg'))
    annot_mats_list = sorted(glob(f'{config.db_dir}/{dataset_subdir}/*.mat'))
    print(f'Total Images: {len(image_paths_list)}, Total Annots: {len(annot_mats_list)}')

    dataset = Dataset_AFLW2000(
        image_paths=image_paths_list,
        annot_mat_paths=annot_mats_list,
        config=config,
        transforms=get_test_transforms(config)
    )
    loader = DataLoader(
        dataset=dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.db_worker_count
    )
    return loader



def create_BIWI_dataset(config: Config, db_type: str):
    if db_type == 'biwi70_train':
        db_path = f'{config.db_dir}/BIWI_train.npz'  
    elif db_type == 'biwi30_test':
        db_path = f'{config.db_dir}/BIWI_test.npz'  
    elif db_type == 'biwi_test':
        db_path = f'{config.db_dir}/BIWI_noTrack.npz'  
        
    db_dict = np.load(db_path)
    img_size = db_dict['img_size']  # image size is 64*64

    imgs_list, pose_list = [], []
    for img, cont_labels in tqdm(zip(db_dict['image'], db_dict['pose'])):
        [yaw, pitch, roll] = cont_labels  # in degrees
        imgs_list.append(img)
        pose_list.append([yaw, pitch, roll])
    print(f'{db_type}:: Total Images: {len(imgs_list)}')
    
    if db_type == 'biwi70_train':
        shuffle = True
            
        print('Flipping...') # Flip after splitting
        for img, cont_labels in tqdm(zip(db_dict['image'], db_dict['pose'])):
            [yaw, pitch, roll] = cont_labels  # in degrees
            img, yaw, pitch, roll = random_horizontal_flip(img, yaw, pitch, roll, p=1.0)
            imgs_list.append(img)
            pose_list.append([yaw, pitch, roll])

        print(f'BIWI:: {db_type} :: Total Images After: {len(imgs_list)}, Total Annots: {len(pose_list)}')

        dataset = Dataset_BIWI(
            images=imgs_list, 
            poses=pose_list, 
            config=config, 
            flip=False,
            transforms=get_train_transforms(config),
        )
        loader = DataLoader(
            dataset=dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.db_worker_count,
            # prefetch_factor=4
        )
    else:
        shuffle = False
        dataset = Dataset_BIWI(
            images=imgs_list, 
            poses=pose_list, 
            config=config, 
            flip=False,
            transforms=get_test_transforms(config)
        )
        loader = DataLoader(
            dataset=dataset,
            batch_size=config.batch_size,
            shuffle=shuffle,
            num_workers=config.db_worker_count
        )
    return loader