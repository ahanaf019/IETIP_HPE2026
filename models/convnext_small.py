from models.efficientnet import _initialize_weights
import torchvision.models as tv_models
import torch.nn as nn



class ConvNeXtSmall_HPE(nn.Module):
    def __init__(self, config, pretrain=True):
        super().__init__()
        print("Initializing ConvNeXt-Small...")
        
        self.backbone = tv_models.convnext_small(
            weights=tv_models.ConvNeXt_Small_Weights.IMAGENET1K_V1
        )
        
        feature_dim = self.backbone.classifier[2].in_features # 768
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