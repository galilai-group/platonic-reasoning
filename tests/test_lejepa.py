import torch

from platonic.lejepa import LeJEPA


def _model():
    torch.manual_seed(0)
    m = LeJEPA("vit_tiny_patch16_224", projector=torch.nn.Linear(8, 4), lamb=0.1)
    m.backbone = torch.nn.Linear(6, 8)
    return m.train()


def test_global_views_alone():
    """Without local views, the invariance pulls every view to the mean of all views."""
    m, views = _model(), [torch.randn(5, 6) for _ in range(3)]
    out = m(global_views=views, local_views=[])
    z = m.projector(m.backbone(torch.stack(views)))
    assert torch.allclose(out.inv_loss, (z - z.mean(0)).square().mean())
    assert out.embedding.shape == (15, 8) and out.loss.requires_grad


def test_local_views_unchanged():
    """With local views, the forward is stable-pretraining's: the same loss as a 2 + 1 split by hand."""
    m, views = _model(), [torch.randn(5, 6) for _ in range(3)]
    m.sigreg.global_step.zero_()
    out = m(global_views=views[:2], local_views=views[2:])
    m.sigreg.global_step.zero_()
    z = m.projector(m.backbone(torch.stack(views)))
    assert torch.allclose(out.loss, m._compute_loss(z, 2, m.sigreg, m.lamb)[0])
