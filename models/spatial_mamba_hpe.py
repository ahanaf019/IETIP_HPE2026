from torch import nn as nn
import torch


from models.spatial_mamba.spatialmamba import SpatialMamba
class SpatialMambaHPE(nn.Module):
    def __init__(self, config, pretrained=True):
        super().__init__()
        self.model = SpatialMamba(
            in_chans=3, 
            patch_size=4, 
            num_classes=1000, 
            depths=[ 2, 4, 21, 5], 
            dims=64, 
            d_state=1,
            dt_init='random',
            mlp_ratio=4.0,
            drop_rate=0.0,
            drop_path_rate=0.3
        )
        self.model.load_state_dict(torch.load('weights/spatialmamba_small_224_1k.pth', weights_only=False)['model'])
        print('WEIGHTS LOADED')
        # Remove original head
        input_size = 512
        print(input_size)
        self.model.head = nn.Identity()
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
