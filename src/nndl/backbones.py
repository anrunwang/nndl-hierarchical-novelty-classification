"""The three ViT-B backbones (768-d features), DINOv2 ViT-L/14 (1024-d), and feature extraction."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class BackboneSpec:
    """Input size, normalisation and feature size of one backbone."""
    name: str
    img_size: int
    mean: tuple
    std: tuple
    feature_dim: int = 768


BACKBONE_SPECS = {
    "sup_vit_b16": BackboneSpec("sup_vit_b16", 224, IMAGENET_MEAN, IMAGENET_STD),
    "clip_vit_b16": BackboneSpec("clip_vit_b16", 224, CLIP_MEAN, CLIP_STD),
    "dinov2_vit_b14": BackboneSpec("dinov2_vit_b14", 196, IMAGENET_MEAN, IMAGENET_STD),
    "dinov2_vit_l14": BackboneSpec("dinov2_vit_l14", 196, IMAGENET_MEAN, IMAGENET_STD, 1024),
}


def build_backbone(name: str, pretrained: bool = True) -> nn.Module:
    """Backbone mapping (B, 3, S, S) images to (B, feature_dim) CLS features."""
    if name == "sup_vit_b16":
        import torchvision
        model = torchvision.models.vit_b_16(weights="IMAGENET1K_V1" if pretrained else None)
        model.heads = nn.Identity()
        return model
    if name == "clip_vit_b16":
        import open_clip
        # OpenAI's CLIP weights were trained with QuickGELU; the plain "ViT-B-16" config uses nn.GELU.
        visual = open_clip.create_model("ViT-B-16-quickgelu", pretrained="openai" if pretrained else None).visual
        visual.proj = None
        return visual
    if name == "dinov2_vit_b14":
        import timm
        arch = "vit_base_patch14_dinov2.lvd142m" if pretrained else "vit_base_patch14_dinov2"
        return timm.create_model(arch, pretrained=pretrained, img_size=196, num_classes=0)
    if name == "dinov2_vit_l14":
        import timm
        arch = "vit_large_patch14_dinov2.lvd142m" if pretrained else "vit_large_patch14_dinov2"
        return timm.create_model(arch, pretrained=pretrained, img_size=196, num_classes=0)
    raise KeyError(name)


@torch.no_grad()
def extract_features(backbone: nn.Module, loader: DataLoader, device: str = "cpu"):
    """Features and file names for every item, in eval mode; restores the module's train flag."""
    was_training = backbone.training
    backbone.eval()
    feats, names = [], []
    for x, _, _, files in loader:
        feats.append(backbone(x.to(device)).float().cpu())
        names.extend(files)
    backbone.train(was_training)
    return torch.cat(feats), names
