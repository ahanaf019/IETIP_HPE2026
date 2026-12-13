from config import Config
from models.convnext_small import ConvNeXtSmall_HPE
from models.efficientnet import EfficientNetV2Single_HPE
from models.swin import SwinV2Single_HPE
from models.regnet import RegNetX16GF_HPE
from models.coatnet import CoAtNet_HPE
from models.maxvit import MaxViTSmall_HPE


def get_model(config: Config):
    if config.model == 'efficientnetv2_s': 
        return EfficientNetV2Single_HPE(config, pretrain=True)
    elif config.model == 'convnext_small':
        return ConvNeXtSmall_HPE(config, pretrain=True)
    elif config.model == 'regnetx16gf':
        return RegNetX16GF_HPE(config, pretrain=True)
    elif config.model == 'swinv2_s': # 
        return SwinV2Single_HPE(config, pretrain=True)
    elif config.model == 'maxvit_small':
        return MaxViTSmall_HPE(config, pretrain=True)
    elif config.model == 'coatnet_rmlp':
        return CoAtNet_HPE(config, pretrain=True)
    elif config.model == 'mambavision_hpe':
        from models.mambavision import MambaVisionHPE
        return MambaVisionHPE()
    elif config.model == 'inception_mamba':
        from models.inception_mamba_hpe import InceptionMamba
        return InceptionMamba(config, pretrained=True)
    elif config.model == 'spatial_mamba':
        from models.spatial_mamba_hpe import SpatialMambaHPE
        return SpatialMambaHPE(config, pretrained=True)
