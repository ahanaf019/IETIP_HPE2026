from config import Config
import torch
from losses import *
import math
from torch.optim.lr_scheduler import _LRScheduler

def get_optimizer(params, config: Config):
    if config.optimizer == 'adam':
        return torch.optim.Adam(params, lr=config.lr, weight_decay=config.weight_decay)
    if config.optimizer == 'adamw':
        return torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    if config.optimizer == 'sgd':
        return torch.optim.SGD(params, lr=config.lr, weight_decay=config.weight_decay)

    
def infinite_iterator(loader: torch.utils.data.DataLoader):
    while True:
        for batch in loader:
            yield batch



class PolynomialDecayLR(torch.optim.lr_scheduler.LRScheduler):
    """Polynomial learning rate decay scheduler"""
    
    def __init__(self, optimizer, total_iters, end_lr=0., power=1.0, last_epoch=-1):
        self.total_iters = total_iters
        self.end_lr = end_lr
        self.power = power
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch == 0:
            return [group['initial_lr'] for group in self.optimizer.param_groups]
        
        lr_list = []
        for base_lr in self.base_lrs:
            lr = (base_lr - self.end_lr) * ((1 - self.last_epoch / self.total_iters) ** self.power) + self.end_lr
            lr_list.append(lr)
        
        return lr_list


class ExponentialDecayLR(_LRScheduler):
    def __init__(self, optimizer, T_max, eta_min=0.0, last_epoch=-1):
        self.T_max = 1 if T_max == 0 else T_max
        self.eta_min = eta_min

        # compute gamma per param group based on base_lr
        self.gamma = [
            (eta_min / base_lr) ** (1 / T_max) if base_lr > 0 else 1.0
            for base_lr in optimizer.param_groups[0]['initial_lr'] 
            if 'initial_lr' in optimizer.param_groups[0]
        ] if False else None  # placeholder (we compute per group below)

        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        # recompute gamma per param group dynamically (safe & simple)
        lrs = []
        for base_lr in self.base_lrs:
            if base_lr == 0:
                lrs.append(0.0)
                continue

            gamma = (self.eta_min / base_lr) ** (1 / self.T_max)
            lr = base_lr * (gamma ** self.last_epoch)

            # clamp to eta_min
            lr = max(lr, self.eta_min)
            lrs.append(lr)

        return lrs