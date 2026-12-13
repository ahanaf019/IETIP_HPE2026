# InceptionMamba
from torch import nn as nn
import torch

from models.inception_mamba.inceptionmamba import inceptionmamba_small
class InceptionMamba(nn.Module):
    def __init__(self, config, pretrained=True):
        super().__init__()
        model = inceptionmamba_small(pretrained=True)
        self.model = nn.Sequential(
            model.stem,
            model.stages[0],
            model.stages[1],
            model.stages[2],
            model.stages[3],
            nn.AdaptiveAvgPool2d((1,1)),
        )
        # Remove original head
        input_size = 576
        print(input_size)
        # self.model.model.head = nn.Identity()
        print(input_size)
        # self.model.requires_grad_(False)

        self.inter = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(input_size, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.fc = nn.Linear(512, 6)
        _initialize_weights(self.inter)
        _initialize_weights(self.fc)
    
    def forward(self, x):
        x_feat = self.model(x)
        x1 = self.inter(x_feat)
        x_out = self.fc(x1)
        # return x_out, x_feat
        return x_out, x1


def _initialize_weights(module: nn.Module):
    """
    Initialize weights for classification head.
    """
    # Initialize classification head
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
