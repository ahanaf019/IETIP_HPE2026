from torchvision import models
from torch import nn as nn
import torch

class EfficientNetV2Single_HPE(nn.Module):
    def __init__(self, config, pretrain=True):
        super().__init__()
        print("Initializing EfficientNetV2-S...")
        
        self.backbone = models.efficientnet_v2_s(
            weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
        )
        
        feature_dim = self.backbone.classifier[1].in_features 
        self.backbone.classifier = nn.Identity() 

        self.inter = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(feature_dim, 512), 
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.fc = nn.Linear(512, 6)

        _initialize_weights(self.inter)
        _initialize_weights(self.fc)

    def forward(self, x):
        x_feat = self.backbone(x)
        x1 = self.inter(x_feat)
        out = self.fc(x1)
        return out, x1  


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