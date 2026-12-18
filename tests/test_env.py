"""Environment smoke tests: imports, devices, and the unzipped data."""
import pytest
import torch
import torchvision

from nndl import paths


def test_imports():
    import numpy, pandas, scipy.stats, sklearn, wandb  # noqa: F401
    assert int(torch.__version__.split(".")[0]) >= 2
    assert torchvision.__version__


def test_backbone_configs_available():
    import open_clip
    import timm
    assert ("ViT-B-16", "openai") in open_clip.list_pretrained()
    assert "vit_base_patch14_dinov2.lvd142m" in timm.list_models(pretrained=True)
    assert "IMAGENET1K_V1" in torchvision.models.ViT_B_16_Weights.__members__


def test_best_device_runs_a_matmul():
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    x = torch.randn(64, 64, device=dev)
    assert torch.allclose((x @ torch.eye(64, device=dev)).cpu(), x.cpu(), atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_cuda_resnet50_forward():
    m = torchvision.models.resnet50(weights=None).cuda().eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(torch.randn(8, 3, 224, 224, device="cuda"))
    assert out.shape == (8, 1000)


@pytest.mark.data
@pytest.mark.skipif(not paths.TRAIN_DIR.exists(), reason="run scripts/prepare_data.sh first")
def test_unzipped_image_counts():
    assert len(list(paths.TRAIN_DIR.glob("*.jpg"))) == 6288
    assert len(list(paths.TEST_DIR.glob("*.jpg"))) == 11180
    assert not (paths.DATA / "__MACOSX").exists()


def test_csvs_present():
    for p in (paths.TRAIN_CSV, paths.SUPER_MAP_CSV, paths.SUB_MAP_CSV, paths.EXAMPLE_PRED_CSV):
        assert p.exists(), p


@pytest.mark.slow
def test_library_backbones_give_768_features():
    """Each library model, with random weights, yields a 768-d CLS feature as configured."""
    import open_clip
    import timm

    vit = torchvision.models.vit_b_16(weights=None).eval()
    vit.heads = torch.nn.Identity()
    clip = open_clip.create_model("ViT-B-16", pretrained=None).visual.eval()
    clip.proj = None
    dino = timm.create_model("vit_base_patch14_dinov2", pretrained=False, img_size=196, num_classes=0).eval()
    with torch.no_grad():
        assert vit(torch.randn(2, 3, 224, 224)).shape == (2, 768)
        assert clip(torch.randn(2, 3, 224, 224)).shape == (2, 768)
        x = torch.randn(2, 3, 196, 196)
        assert dino(x).shape == (2, 768)
        assert dino.forward_features(x).shape[1] == 1 + 196


def test_normalisation_constants_match_libraries():
    """BACKBONE_SPECS uses each library's own mean and std."""
    import open_clip
    import timm
    from nndl.backbones import BACKBONE_SPECS

    tv = torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1.transforms()
    dino = timm.get_pretrained_cfg("vit_base_patch14_dinov2.lvd142m")
    assert BACKBONE_SPECS["sup_vit_b16"].mean == pytest.approx(tuple(tv.mean))
    assert BACKBONE_SPECS["sup_vit_b16"].std == pytest.approx(tuple(tv.std))
    assert BACKBONE_SPECS["clip_vit_b16"].mean == pytest.approx(open_clip.OPENAI_DATASET_MEAN)
    assert BACKBONE_SPECS["clip_vit_b16"].std == pytest.approx(open_clip.OPENAI_DATASET_STD)
    assert BACKBONE_SPECS["dinov2_vit_b14"].mean == pytest.approx(dino.mean)
    assert BACKBONE_SPECS["dinov2_vit_b14"].std == pytest.approx(dino.std)
    assert BACKBONE_SPECS["dinov2_vit_b14"].img_size == 196


@pytest.mark.slow
@pytest.mark.parametrize("name", ["sup_vit_b16", "clip_vit_b16", "dinov2_vit_b14"])
def test_build_backbone_shape(name):
    """build_backbone returns (B, 768) at the spec's input size."""
    from nndl.backbones import BACKBONE_SPECS, build_backbone

    s = BACKBONE_SPECS[name].img_size
    with torch.no_grad():
        out = build_backbone(name, pretrained=False).eval()(torch.randn(2, 3, s, s))
    assert out.shape == (2, 768)


@pytest.mark.net
@pytest.mark.slow
@pytest.mark.parametrize("name", ["sup_vit_b16", "clip_vit_b16", "dinov2_vit_b14"])
def test_pretrained_weights_load(name):
    """Pretrained weights download and load."""
    from nndl.backbones import build_backbone

    assert sum(p.numel() for p in build_backbone(name, pretrained=True).parameters()) > 80e6


@pytest.mark.slow
def test_clip_uses_quickgelu():
    """The CLIP backbone uses QuickGELU, the activation OpenAI's weights were trained with."""
    from open_clip.transformer import QuickGELU
    from nndl.backbones import build_backbone

    assert any(isinstance(m, QuickGELU) for m in build_backbone("clip_vit_b16", pretrained=False).modules())
