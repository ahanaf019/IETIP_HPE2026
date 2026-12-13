import cv2
import numpy as np
import torch
import torch.nn as nn
import random
import matplotlib.pyplot as plt
import os
import torch.backends.cudnn as cudnn


def set_reproducable(seed=42):
    # os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if seed == 0:  # slower, more reproducible
        cudnn.benchmark, cudnn.deterministic = False, True
    else:  # faster, less reproducible
        cudnn.benchmark, cudnn.deterministic = True, False


def save_state(save_path: str, model: nn.Module, optim: torch.optim.Optimizer=None, scheduler:torch.optim.lr_scheduler.LRScheduler=None, ema_model: nn.Module=None, info: dict | None = None):
    state_dict = {
        'model_state': model.state_dict(),
        'optim_state': optim.state_dict(), 
        'scheduler_state': scheduler.state_dict() if scheduler is not None else None, 
        'ema_state': ema_model.state_dict() if ema_model is not None else None, 
        'info': info
    }
    try:
        torch.save(state_dict, save_path)
        print(f'State saved.')
        # print('Info:', info)
    except Exception as e:
        print(f'ERROR: {e}')


def load_state(path: str, model: nn.Module=None, optim: torch.optim.Optimizer=None, scheduler:torch.optim.lr_scheduler.LRScheduler=None, ema_model: nn.Module=None)-> tuple[nn.Module, torch.optim.Optimizer]:
    obj = torch.load(path, weights_only=False)
    if model is not None:
        model.load_state_dict(obj['model_state'])
        print('Model State Loaded')
    if optim is not None:
        optim.load_state_dict(obj['optim_state'])
        print('Optimizer State Loaded')
    if scheduler is not None:
        scheduler.load_state_dict(obj['scheduler_state'])
        print('Scheduler State Loaded')
    if ema_model is not None:
        ema_model.load_state_dict(obj['ema_state'])
        print('EMA State Loaded')
    print(f'Loaded state.')
    return model, optim, scheduler, ema_model, obj['info']


def denormalize(image, mean, std):
    mean = torch.tensor(mean).view(1, 1, -1)
    std = torch.tensor(std).view(1, 1, -1)
    return image * std + mean


def draw_axis(img, pitch, yaw, roll, tdx=None, tdy=None, size=100, degrees=True):
    img = img.copy()
    yaw = -yaw
    if degrees:
        pitch = np.deg2rad(pitch)
        yaw = np.deg2rad(yaw)
        roll = np.deg2rad(roll)

    # Rotation matrix components
    sin_yaw = np.sin(yaw)
    cos_yaw = np.cos(yaw)
    sin_pitch = np.sin(pitch)
    cos_pitch = np.cos(pitch)
    sin_roll = np.sin(roll)
    cos_roll = np.cos(roll)

    # Get 2D center
    if tdx is None or tdy is None:
        height, width = img.shape[:2]
        tdx = width // 2
        tdy = height // 2

    # X-Axis (Red)
    x1 = size * (cos_yaw * cos_roll) + tdx
    y1 = size * (cos_pitch * sin_roll + sin_pitch * sin_yaw * cos_roll) + tdy

    # Y-Axis (Green)
    x2 = size * (-cos_yaw * sin_roll) + tdx
    y2 = size * (cos_pitch * cos_roll - sin_pitch * sin_yaw * sin_roll) + tdy

    # Z-Axis (Blue)
    x3 = size * (sin_yaw) + tdx
    y3 = size * (-cos_yaw * sin_pitch) + tdy

    # Draw the axes
    cv2.line(img, (int(tdx), int(tdy)), (int(x1), int(y1)), (0, 0, 255), 2)  # X
    cv2.line(img, (int(tdx), int(tdy)), (int(x2), int(y2)), (0, 255, 0), 2)  # Y
    cv2.line(img, (int(tdx), int(tdy)), (int(x3), int(y3)), (255, 0, 0), 2)  # Z
    # Pitch corresponds to the Red axis,
    # Yaw to the Green axis,
    # Roll to the Blue axis.

    return img




def plot_from_db(loader, plot_title, save_path, count=16):
    db_iter = iter(loader)
    samples = next(db_iter)
    images = samples[0].permute(0, 2, 3, 1).numpy()
    print(images.shape)
    yaw, pitch, roll = samples[2][0]
    t3dx, t3dy, _ = int(images[0].shape[1]/2), int(images[0].shape[1]/2), -1
    filenames = samples[2][4]
    
    plot_samples(images, pitch, yaw, roll, t3dx, t3dy, filenames, plot_title, save_path, count)


def plot_samples(images, pitch, yaw, roll, t3dx, t3dy, filenames, plot_title, save_path, count=16):
    dim = int(np.ceil(np.sqrt(count)))
    plt.figure(figsize=(count, count))

    for i in range(count):
        image = images[i]
        image = denormalize(torch.tensor(image), mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        image = image.numpy() * 255
        image = image.astype(np.uint8)
        filename = filenames[i].split('/')[-2:]
        filename = '/'.join(filename)
        plt.subplot(dim, dim, i+1)
        image = draw_axis(image, pitch[i], yaw[i], roll[i], t3dx, t3dy)
        plt.axis('off')
        plt.imshow(image)
        plt.title(f'{filename}\nP: {pitch[i]:0.3f}, Y: {yaw[i]:0.3f}, R: {roll[i]:0.3f}')
    plt.suptitle(plot_title)
    plt.tight_layout()
    plt.savefig(save_path + '/' + plot_title + '.jpeg')