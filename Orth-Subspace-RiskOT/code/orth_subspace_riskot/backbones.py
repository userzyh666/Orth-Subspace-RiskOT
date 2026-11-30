"""Frozen visual backbone feature extractors and image preprocessing.

Supports:
  - DINOv2 ViT-S/14 and ViT-B/14 (via torch.hub or optional local repo/checkpoint)
  - DINOv3 ViT-L/16 (via optional local repository and checkpoint)
  - WideResNet-50-2 layer2+layer3 concatenated patch features (stride 8, D=1536)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms as T

from .math_utils import resolve_device

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImagePreprocessor:
    """Resize, normalize, and crop image to an exact multiple of the backbone patch stride."""

    def __init__(self, resolution: int, patch_stride: int) -> None:
        self.patch_stride = int(patch_stride)
        self.transform = T.Compose(
            [
                T.Resize((resolution, resolution), T.InterpolationMode.BICUBIC, antialias=True),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __call__(self, image: Image.Image) -> tuple[torch.Tensor, tuple[int, int]]:
        x = self.transform(image.convert("RGB"))
        _, h, w = x.shape
        ph = h - (h % self.patch_stride)
        pw = w - (w % self.patch_stride)
        return x[:, :ph, :pw], (ph // self.patch_stride, pw // self.patch_stride)


class FrozenBackbone:
    """Base interface for frozen patch-feature extractors."""

    name: str = "base"
    patch_stride: int = 14
    dim: int = 0

    def __init__(self, device: str | torch.device | None = None) -> None:
        self.device = resolve_device(device)
        self.use_amp = self.device.type == "cuda"

    @torch.inference_mode()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        """Extract patch features of shape (B, C, D) in float32."""
        raise NotImplementedError


class DinoV2Backbone(FrozenBackbone):
    """Frozen DINOv2 ViT-S/14 or ViT-B/14 extractor."""

    patch_stride = 14

    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        device: str | torch.device | None = None,
        weights_path: Optional[str] = None,
        repo_dir: Optional[str] = None,
    ) -> None:
        super().__init__(device)
        if model_name not in ("dinov2_vits14", "dinov2_vitb14"):
            raise ValueError(f"Unsupported DINOv2 variant: {model_name}")
        self.name = model_name
        self.dim = 384 if model_name == "dinov2_vits14" else 768

        if repo_dir is not None:
            model = torch.hub.load(repo_dir, model_name, source="local", pretrained=(weights_path is None))
        else:
            model = torch.hub.load("facebookresearch/dinov2", model_name, pretrained=(weights_path is None))
        if weights_path is not None:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        if self.use_amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.model.get_intermediate_layers(x, n=1)[-1]
        else:
            out = self.model.get_intermediate_layers(x, n=1)[-1]
        return out.float()


class DinoV3Backbone(FrozenBackbone):
    """Frozen DINOv3 ViT-L/16 extractor (requires local repository and checkpoint)."""

    patch_stride = 16
    dim = 1024

    def __init__(
        self,
        model_name: str = "dinov3_vitl16",
        device: str | torch.device | None = None,
        weights_path: Optional[str] = None,
        repo_dir: Optional[str] = None,
    ) -> None:
        super().__init__(device)
        if repo_dir is None or weights_path is None:
            raise ValueError("DinoV3Backbone requires both --repo-dir and --weights paths.")
        sys.path.insert(0, str(Path(repo_dir).resolve()))
        from dinov3.hub import backbones as v3  # type: ignore[import-not-found]

        self.name = model_name
        self.model = getattr(v3, model_name)(pretrained=True, weights=str(weights_path)).to(self.device).eval()

    @torch.inference_mode()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        if self.use_amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.model.get_intermediate_layers(x, n=1)[-1]
        else:
            out = self.model.get_intermediate_layers(x, n=1)[-1]
        return out.float()


class WideResNet50Backbone(FrozenBackbone):
    """Frozen WideResNet-50-2 PatchCore-style multi-scale extractor (layer2 + upsampled layer3)."""

    name = "wrn50_2"
    patch_stride = 8
    dim = 1536

    def __init__(
        self,
        device: str | torch.device | None = None,
        weights_path: Optional[str] = None,
    ) -> None:
        super().__init__(device)
        from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

        if weights_path is not None:
            model = wide_resnet50_2(weights=None)
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
        else:
            model = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def extract(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if self.use_amp else torch.no_grad()
        with ctx:
            h = self.model.relu(self.model.bn1(self.model.conv1(x)))
            h = self.model.layer1(self.model.maxpool(h))
            f2 = self.model.layer2(h)
            f3 = F.interpolate(self.model.layer3(f2), size=f2.shape[-2:], mode="nearest")
            feat = torch.cat([f2, f3], dim=1).float()
            return feat.flatten(2).transpose(1, 2).contiguous()


def build_backbone(
    name: str,
    device: str | torch.device | None = None,
    weights_path: Optional[str] = None,
    repo_dir: Optional[str] = None,
) -> FrozenBackbone:
    """Factory function constructing any supported frozen visual backbone."""
    if name in ("dinov2_vits14", "dinov2_vitb14"):
        return DinoV2Backbone(name, device=device, weights_path=weights_path, repo_dir=repo_dir)
    if name == "wrn50_2":
        return WideResNet50Backbone(device=device, weights_path=weights_path)
    if name.startswith("dinov3_"):
        return DinoV3Backbone(name, device=device, weights_path=weights_path, repo_dir=repo_dir)
    raise ValueError(f"Unsupported backbone '{name}'. Choose from dinov2_vits14, dinov2_vitb14, wrn50_2, dinov3_vitl16.")


def extract_image_features(
    backbone: FrozenBackbone,
    image_paths: list[Path],
    resolution: int = 448,
    batch_size: int = 16,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Extract patch feature array (N, C, D) and spatial grid (H, W) for a list of images."""
    pre = ImagePreprocessor(resolution, backbone.patch_stride)
    tensors: list[torch.Tensor] = []
    grid_hw: Optional[tuple[int, int]] = None
    for path in image_paths:
        with Image.open(path) as img:
            x, grid = pre(img)
        if grid_hw is None:
            grid_hw = grid
        tensors.append(x)

    if not tensors or grid_hw is None:
        raise ValueError("No images provided for feature extraction.")

    chunks: list[np.ndarray] = []
    for start in range(0, len(tensors), batch_size):
        xb = torch.stack(tensors[start : start + batch_size], dim=0)
        feats = backbone.extract(xb).cpu().numpy().astype(np.float32)
        chunks.append(feats)
    return np.concatenate(chunks, axis=0), grid_hw
