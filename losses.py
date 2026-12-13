import torch
import torch.nn as nn
from utils.dataset_utils import compute_euler_angles_from_rotation_matrices

# Reference: TokenHPE, 6DRepNet
#matrices batch*3*3
#both matrix are orthogonal rotation matrices
#out theta between 0 to 180 degree batch
class GeodesicLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.eps = 1e-7
        self.reduction = reduction
    

    def forward(self, output, target):
        """
        m1: ground truth rotation matrix.
        m2: predicted rotation matrix.
        """
        # both matrices are orthogonal rotation matrices
        m = torch.bmm(target.reshape(-1, 3, 3), output.reshape(-1, 3, 3).transpose(1, 2))  # shape: batch*3*3
        cos = (m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2] - 1) / 2
        theta = torch.acos(torch.clamp(cos, -1 + self.eps, 1 - self.eps))
        
        if self.reduction == 'mean':
            return torch.mean(theta)
        elif self.reduction == None:
            return theta


class GeodesicLossWithPenalty(nn.Module):
    def __init__(self, rotation_limit_degrees=90.0, alpha=0.1, reduction='mean'):
        super().__init__()
        self.eps = 1e-7
        self.alpha = alpha
        self.rotation_limit = rotation_limit_degrees
        self.reduction = reduction
        self.geodesic = GeodesicLoss(reduction=None)

    def forward(self, output, target):
        """
        output: predicted rotation matrix.
        target: ground truth rotation matrix.
        """

        # Per-sample geodesic loss
        g_loss = self.geodesic(output, target)

        out_euler = compute_euler_angles_from_rotation_matrices(output.reshape((-1, 3, 3)), use_gpu=True, gpu_id=0, return_in_degrees=False)

        # Rotation limit in radians
        limit_rad = self.rotation_limit * torch.pi / 180.0

        # Per-sample penalty
        range_penalty = torch.relu(
            torch.abs(out_euler) - limit_rad
        ).mean(dim=1)

        total_loss = g_loss + self.alpha * range_penalty

        if self.reduction == 'mean':
            return total_loss.mean()
        elif self.reduction == 'sum':
            return total_loss.sum()
        elif self.reduction is None or self.reduction == 'none':
            return total_loss
