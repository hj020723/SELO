"""ACDC road scenes for training, evaluation, and full-frame diagnostics."""

from collections.abc import Callable
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _data_dir(root: Path, archive: str, folder: str) -> Path:
    """Support both flat layouts and ACDC archives nested up to two levels deep."""
    if (root / archive).exists():
        return root / archive / folder
    for child in root.iterdir():
        if not child.is_dir():
            continue
        if (child / archive).exists():
            return child / archive / folder
        for nested in child.iterdir():
            if (nested / archive).exists():
                return nested / archive / folder
    return root / folder


def _resize_image(image: Image.Image, short_side: int) -> Image.Image:
    width, height = image.size
    if height < width:
        size = (int(width * short_side / height), short_side)
    else:
        size = (short_side, int(height * short_side / width))
    return image.resize(size, Image.BILINEAR)


def normalize_image(image: Image.Image) -> torch.Tensor:
    return TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)


def denormalize_image(image: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN, device=image.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=image.device).view(3, 1, 1)
    rgb = (image.detach() * std + mean).clamp(0, 1)
    return (rgb * 255).byte().permute(1, 2, 0).cpu().numpy()


class _ACDCImages(Dataset):
    CONDITIONS: ClassVar[list[str]] = ["fog", "night", "rain", "snow"]

    def __init__(self, root, split, conditions, resize, *, labeled=False):
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.conditions = conditions
        self.resize = resize
        self.images: list[Path] = []
        self.image_conditions: list[str] = []
        self.labels: list[Path] = []

        rgb_base = _data_dir(self.root, "rgb_anon_trainvaltest", "rgb_anon")
        label_base = _data_dir(self.root, "gt_trainval", "gt") if labeled else None
        for condition in self.conditions:
            if condition not in self.CONDITIONS:
                raise ValueError(f"Invalid condition: {condition}. Must be one of {self.CONDITIONS}")
            image_dir = rgb_base / condition / split
            if not image_dir.exists():
                print(f"Warning: {image_dir} does not exist")
                continue
            for image_path in sorted(image_dir.rglob("*_rgb_anon.png")):
                if label_base is not None:
                    relative = image_path.relative_to(rgb_base)
                    label_name = image_path.name.replace("_rgb_anon.png", "_gt_labelTrainIds.png")
                    label_path = label_base / relative.parent / label_name
                    if not label_path.exists():
                        continue
                    self.labels.append(label_path)
                self.images.append(image_path)
                self.image_conditions.append(condition)

        print(f"Loaded {len(self.images)} images from ACDC {split} split")
        for condition in self.conditions:
            print(f"  {condition}: {self.image_conditions.count(condition)} images")

    def __len__(self) -> int:
        return len(self.images)

    def _sample(self, idx: int, image: Image.Image) -> dict:
        return {
            "image": normalize_image(image),
            "condition": self.image_conditions[idx],
            "path": str(self.images[idx]),
        }


class ACDCDataset(_ACDCImages):
    """Unlabeled images with random cropping and horizontal flips."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        conditions: list[str] | None = None,
        transform: Callable | None = None,
        resize: int = 1024,
        crop_size: tuple[int, int] | None = (512, 512),
    ):
        super().__init__(root, split, conditions or self.CONDITIONS, resize)
        self.transform = transform
        self.crop_size = crop_size

    def __getitem__(self, idx: int) -> dict:
        with Image.open(self.images[idx]) as source:
            image = _resize_image(source.convert("RGB"), self.resize)

        if self.crop_size is not None:
            crop_height, crop_width = self.crop_size
            pad_bottom = max(crop_height - image.height, 0)
            pad_right = max(crop_width - image.width, 0)
            if pad_bottom or pad_right:
                image = TF.pad(image, [0, 0, pad_right, pad_bottom], padding_mode="reflect")
            top = torch.randint(0, image.height - crop_height + 1, (1,)).item()
            left = torch.randint(0, image.width - crop_width + 1, (1,)).item()
            image = TF.crop(image, top, left, crop_height, crop_width)

        if torch.rand(1).item() > 0.5:
            image = TF.hflip(image)
        sample = self._sample(idx, image)
        if self.transform is not None:
            sample["image"] = self.transform(sample["image"])
        return sample


class ACDCFullFrameDataset(_ACDCImages):
    """Resize without cropping and pad to the encoder stride of 32."""

    def __init__(
        self,
        root: str,
        split: str = "val",
        conditions: list[str] | None = None,
        resize: int = 540,
        *,
        labeled: bool = False,
    ):
        if conditions is None:
            conditions = list(self.CONDITIONS)
        super().__init__(root, split, conditions, int(resize), labeled=labeled)

    def __getitem__(self, idx: int) -> dict:
        with Image.open(self.images[idx]) as source:
            original_size = (source.height, source.width)
            image = _resize_image(source.convert("RGB"), self.resize)
        size = image.size
        padding = [0, 0, -image.width % 32, -image.height % 32]
        if any(padding):
            image = TF.pad(image, padding, padding_mode="reflect")
        sample = self._sample(idx, image)
        sample["original_size"] = original_size
        sample["padded_size"] = (image.height, image.width)
        if self.labels:
            with Image.open(self.labels[idx]) as source:
                label = source.resize(size, Image.NEAREST)
            if any(padding):
                label = TF.pad(label, padding, fill=255)
            sample["label"] = torch.from_numpy(np.array(label)).long()
        return sample


class ACDCEvalDataset(ACDCFullFrameDataset):
    """Full frames paired with available ground-truth labels."""

    def __init__(
        self, root: str, split: str = "val", conditions: list[str] | None = None, resize: int = 1024
    ):
        super().__init__(root, split, conditions or self.CONDITIONS, resize, labeled=True)


def get_acdc_class_names() -> list[str]:
    """Get ACDC/Cityscapes class names."""
    return [
        'road',
        'sidewalk',
        'building',
        'wall',
        'fence',
        'pole',
        'traffic light',
        'traffic sign',
        'vegetation',
        'terrain',
        'sky',
        'person',
        'rider',
        'car',
        'truck',
        'bus',
        'train',
        'motorcycle',
        'bicycle',
    ]


def get_acdc_class_colors() -> np.ndarray:
    """Get ACDC/Cityscapes class colors for visualization."""
    return np.array(
        [
            [128, 64, 128],  # road
            [244, 35, 232],  # sidewalk
            [70, 70, 70],  # building
            [102, 102, 156],  # wall
            [190, 153, 153],  # fence
            [153, 153, 153],  # pole
            [250, 170, 30],  # traffic light
            [220, 220, 0],  # traffic sign
            [107, 142, 35],  # vegetation
            [152, 251, 152],  # terrain
            [70, 130, 180],  # sky
            [220, 20, 60],  # person
            [255, 0, 0],  # rider
            [0, 0, 142],  # car
            [0, 0, 70],  # truck
            [0, 60, 100],  # bus
            [0, 80, 100],  # train
            [0, 0, 230],  # motorcycle
            [119, 11, 32],  # bicycle
        ],
        dtype=np.uint8,
    )
