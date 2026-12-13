
import torch.nn as nn
import torch
from utils.dataset_utils import pose_to_onehot
import torch.nn.functional as F
from transformers import AutoModelForImageClassification
from torchvision import models


class ResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.model = nn.Sequential(
            model.conv1, model.bn1, model.relu, 
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
            model.avgpool
        )
        
        

        self.inter = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(2048, 512),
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


