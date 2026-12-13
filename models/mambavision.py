import torch.nn as nn
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageClassification


class MambaVisionHPE(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = AutoModelForImageClassification.from_pretrained(
            "nvidia/MambaVision-S-1K",
            num_labels=1000,
            ignore_mismatched_sizes=True,
            trust_remote_code=True
        )
        # Remove original head
        input_size = self.model.model.head.in_features
        print(input_size)
        self.model.model.head = nn.Identity()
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
        x_feat = self.model(x)['logits']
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


