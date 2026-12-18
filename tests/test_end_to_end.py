"""Whole pipeline on synthetic features, and one timed fine-tuning epoch on the GPU."""
import time

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from nndl.autoencoder import AEConfig, error_matrix
from nndl.classes import ClassSpace
from nndl.evt import fit_novelty
from nndl.rule import decide
from nndl.submission import N_TEST, check_csv, write_csv
from nndl.train_classifier import ProbeConfig, train_probe


@pytest.mark.slow
def test_pipeline_on_synthetic_features(tmp_path, sub2super):
    """Head, autoencoder, out-of-fold thresholds and the rule produce a file that passes the checker."""
    g = torch.Generator().manual_seed(0)
    space = ClassSpace(np.arange(87), sub2super)
    dim = 32
    centers = torch.randn(87, dim, generator=g) * 3
    y = torch.arange(87).repeat_interleave(12)
    feats = centers[y] + 0.3 * torch.randn(len(y), dim, generator=g)
    head = train_probe(feats, y, 87, ProbeConfig(epochs=20), feats.mean(0), feats.std(0)).eval()
    cfg = AEConfig(dim=dim, hidden=32, code=8, epochs_stage1=5, epochs_stage2=10, batch_size=128)
    nov = fit_novelty(feats, y.numpy(), space, cfg, k=2)
    known = centers[torch.randint(0, 87, (N_TEST - 180,), generator=g)]
    test = torch.cat([known + 0.3 * torch.randn_like(known), 10 * torch.randn(180, dim, generator=g)])
    with torch.no_grad():
        p = torch.softmax(head(test), 1).numpy()
    err = error_matrix(nov.enc, nov.dec, (test - nov.mean) / nov.std, 87).numpy()
    sup, sub = decide(p, err, space, nov.tau0, nov.tau_sub)
    write_csv([f"{i}.jpg" for i in range(N_TEST)], sup, sub, tmp_path / "sub.csv")
    assert check_csv(tmp_path / "sub.csv", sub2super) == []
    assert (sup[-180:] == 3).mean() > 0.5


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_one_finetune_epoch_on_gpu(sub2super):
    """One bf16 fine-tuning epoch of the supervised ViT on 256 random images runs and is timed."""
    from nndl.backbones import build_backbone
    from nndl.head import LinearHead
    from nndl.train_classifier import Classifier, FinetuneConfig, train_finetune

    space = ClassSpace(np.arange(87), sub2super)
    items = [(torch.randn(3, 224, 224), int(i % 87), int(sub2super[i % 87]), f"{i}.jpg") for i in range(256)]
    model = Classifier(build_backbone("sup_vit_b16", pretrained=False),
                       LinearHead(768, 87, torch.zeros(768), torch.ones(768)))
    start = time.time()
    train_finetune(model, DataLoader(items, batch_size=64, shuffle=True), space, FinetuneConfig(epochs=1), "cuda")
    print(f"256 images, one epoch: {time.time() - start:.1f}s")
