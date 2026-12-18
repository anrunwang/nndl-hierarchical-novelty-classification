"""Image dataset, eval and augmentation transforms, and seeded loaders."""
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from nndl import paths
from nndl.backbones import BACKBONE_SPECS
from nndl.seed import make_generator, worker_init_fn


def read_train_table() -> pd.DataFrame:
    """Training labels indexed by file name, with columns superclass_index and subclass_index."""
    return pd.read_csv(paths.TRAIN_CSV, index_col="image")[["superclass_index", "subclass_index"]]


class ImageSet(Dataset):
    """Images by file name; items are (x, sub, super, file name), with -1 labels when unlabelled."""

    def __init__(self, files: Sequence[str], root: Path, transform: Callable,
                 labels: pd.DataFrame | None = None):
        self.files = [str(f) for f in files]
        self.root = Path(root)
        self.transform = transform
        if labels is None:
            self.sub = self.sup = np.full(len(self.files), -1)
        else:
            self.sub = labels.loc[self.files, "subclass_index"].to_numpy()
            self.sup = labels.loc[self.files, "superclass_index"].to_numpy()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        with Image.open(self.root / self.files[i]) as img:
            x = self.transform(img.convert("RGB"))
        return x, int(self.sub[i]), int(self.sup[i]), self.files[i]


# Colour jitter at strength 1: YOLO11's hsv_v / hsv_s / hsv_h defaults (brightness, saturation, hue).
JITTER_BASE = (0.4, 0.7, 0.015)


def build_transform(backbone: str, aug: bool, jitter: float = 0.0, gray: float = 0.0) -> Callable:
    """torchvision (v1) Compose: eval resize + normalise, or the YOLO11 augmentation recipe.

    With aug, jitter > 0 adds ColorJitter(brightness 0.4k, saturation 0.7k, hue 0.015k; contrast untouched) and
    gray > 0 adds RandomGrayscale(p=gray), both after RandAugment. With both 0 the recipe is unchanged.
    """
    if (jitter or gray) and not aug:
        raise ValueError("colour jitter and random greyscale are part of the augmentation recipe: set aug=True")
    spec = BACKBONE_SPECS[backbone]
    s, bicubic = spec.img_size, InterpolationMode.BICUBIC
    norm = T.Normalize(spec.mean, spec.std)
    if not aug:
        return T.Compose([T.Resize((s, s), interpolation=bicubic, antialias=True), T.ToTensor(), norm])
    colour = []
    if jitter:
        b, sat, hue = JITTER_BASE
        colour.append(T.ColorJitter(brightness=b * jitter, saturation=sat * jitter, hue=min(hue * jitter, 0.5)))
    if gray:
        colour.append(T.RandomGrayscale(p=gray))
    return T.Compose([
        T.RandomResizedCrop(s, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3), interpolation=bicubic, antialias=True),
        T.RandomHorizontalFlip(0.5),
        T.RandAugment(num_ops=2, magnitude=9),
        *colour,
        T.ToTensor(),
        norm,
        T.RandomErasing(p=0.4),
    ])


def make_loader(ds: Dataset, batch_size: int, shuffle: bool, seed: int,
                num_workers: int = 0) -> DataLoader:
    """DataLoader with a seeded generator and seeded workers."""
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      generator=make_generator(seed), worker_init_fn=worker_init_fn,
                      pin_memory=False, persistent_workers=False)
