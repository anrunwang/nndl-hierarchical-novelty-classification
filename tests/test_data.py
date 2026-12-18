"""Dataset items, the CSV-to-file join, transforms, the augmentation toggle and seeded loaders."""
import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode

from nndl import paths
from nndl.backbones import BACKBONE_SPECS
from nndl.data import ImageSet, build_transform, make_loader, read_train_table

needs_images = pytest.mark.skipif(not paths.TRAIN_DIR.exists(), reason="run scripts/prepare_data.sh first")
NAMES = list(BACKBONE_SPECS)


def _names(t):
    return [type(x).__name__ for x in t.transforms]


def test_read_train_table(train_table):
    """The table is indexed by file name and matches the CSV."""
    t = read_train_table()
    assert len(t) == 6288 and t.index.name == "image"
    assert t.loc["0.jpg", "subclass_index"] == 37 and t.loc["0.jpg", "superclass_index"] == 1


@needs_images
def test_item_labels_and_filename():
    """Items carry the image's own labels and file name; unlabelled items get -1."""
    t = read_train_table()
    tf = build_transform("sup_vit_b16", aug=False)
    x, sub, sup, f = ImageSet(["0.jpg", "1.jpg"], paths.TRAIN_DIR, tf, t)[1]
    assert x.shape == (3, 224, 224) and f == "1.jpg"
    assert (sub, sup) == (t.loc["1.jpg", "subclass_index"], t.loc["1.jpg", "superclass_index"])
    _, sub, sup, f = ImageSet(["5.jpg"], paths.TEST_DIR, tf)[0]
    assert (sub, sup, f) == (-1, -1, "5.jpg")


@pytest.mark.parametrize("name", NAMES)
def test_eval_transform(name):
    """Eval transform: bicubic antialiased resize to the spec size, then the spec's normalisation."""
    spec = BACKBONE_SPECS[name]
    t = build_transform(name, aug=False)
    assert _names(t) == ["Resize", "ToTensor", "Normalize"]
    r = t.transforms[0]
    assert r.interpolation == InterpolationMode.BICUBIC and r.antialias
    x = t(Image.new("RGB", (64, 64), (128, 128, 128)))
    assert x.shape == (3, spec.img_size, spec.img_size)
    want = (128 / 255 - torch.tensor(spec.mean)) / torch.tensor(spec.std)
    assert torch.allclose(x.mean((1, 2)), want, atol=1e-3)
    assert torch.equal(t(Image.new("RGB", (64, 64), (30, 90, 200))), t(Image.new("RGB", (64, 64), (30, 90, 200))))


@pytest.mark.parametrize("name", NAMES)
def test_augmentation_recipe(name):
    """Augmentation on is the YOLO11 recipe, in order, with the doc's parameters."""
    spec = BACKBONE_SPECS[name]
    t = build_transform(name, aug=True)
    assert _names(t) == ["RandomResizedCrop", "RandomHorizontalFlip", "RandAugment", "ToTensor",
                         "Normalize", "RandomErasing"]
    rrc, flip, ra, _, norm, erase = t.transforms
    assert rrc.size == (spec.img_size, spec.img_size)
    assert rrc.scale == (0.5, 1.0) and rrc.ratio == pytest.approx((3 / 4, 4 / 3))
    assert rrc.interpolation == InterpolationMode.BICUBIC
    assert flip.p == 0.5 and (ra.num_ops, ra.magnitude) == (2, 9) and erase.p == 0.4
    assert tuple(norm.mean) == pytest.approx(spec.mean) and tuple(norm.std) == pytest.approx(spec.std)


def test_colour_jitter_and_greyscale():
    """Jitter strength k scales YOLO11's HSV defaults (contrast untouched); both sit after RandAugment."""
    t = build_transform("dinov2_vit_b14", aug=True, jitter=2, gray=0.1)
    assert _names(t) == ["RandomResizedCrop", "RandomHorizontalFlip", "RandAugment", "ColorJitter",
                         "RandomGrayscale", "ToTensor", "Normalize", "RandomErasing"]
    cj, gs = t.transforms[3:5]
    assert cj.brightness == pytest.approx((0.2, 1.8)) and cj.saturation == pytest.approx((0, 2.4))
    assert cj.hue == pytest.approx((-0.03, 0.03)) and cj.contrast is None
    assert gs.p == 0.1
    assert _names(build_transform("dinov2_vit_b14", aug=True, gray=0.2))[3] == "RandomGrayscale"
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    torch.manual_seed(0)
    a = t(img)
    torch.manual_seed(0)
    assert torch.equal(a, t(img))


def test_colour_jitter_needs_aug():
    with pytest.raises(ValueError):
        build_transform("dinov2_vit_b14", aug=False, jitter=1)
    with pytest.raises(ValueError):
        build_transform("dinov2_vit_b14", aug=False, gray=0.1)


def test_augmentation_random_but_seeded():
    """Two augmented draws differ, and the same torch seed repeats a draw."""
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    t = build_transform("sup_vit_b16", aug=True)
    torch.manual_seed(0)
    a, b = t(img), t(img)
    torch.manual_seed(0)
    assert not torch.equal(a, b) and torch.equal(a, t(img))


@needs_images
@pytest.mark.slow
def test_seeded_loader_repeats_with_workers():
    """Two loaders with the same seed and 2 workers yield the same order and augmented tensors."""
    t = read_train_table()
    files = [f"{i}.jpg" for i in range(16)]
    ds = ImageSet(files, paths.TRAIN_DIR, build_transform("sup_vit_b16", aug=True), t)
    runs = [list(make_loader(ds, batch_size=4, shuffle=True, seed=0, num_workers=2)) for _ in range(2)]
    for (x1, _, _, f1), (x2, _, _, f2) in zip(*runs):
        assert list(f1) == list(f2) and torch.equal(x1, x2)
