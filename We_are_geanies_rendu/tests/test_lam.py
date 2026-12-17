import torch
import torch.nn.functional as F

from geanies.lam import LAM
from geanies.train import optimizer


def small(**kw):
    torch.manual_seed(0)
    return LAM(dim=32, heads=2, enc_depth=1, dec_depth=1, T=4, **kw)


def test_shapes_and_encoder_causality():
    model = small().eval()
    x = torch.rand(2, 4, 3, 64, 64) * 2 - 1
    with torch.no_grad():
        x_hat, z, q = model(x)
        assert x_hat.shape == (2, 3, 3, 64, 64) and q.shape == (2, 3, 2)  # 4 actions par défaut : FSQ [2, 2]
        a = model.actions(x)
        assert a.shape == (2, 3) and a.max() < 4
        x2 = x.clone()
        x2[:, 3] = 0  # l'image 3 n'intervient que dans l'action 2 (transition 2 -> 3)
        assert torch.equal(model.actions(x2)[:, :2], a[:, :2])


def test_overfits_one_batch():
    model = small()
    x = torch.rand(2, 4, 3, 64, 64) * 2 - 1
    opt, sched = optimizer(model, 200, lr=3e-3)
    first = None
    for _ in range(200):
        loss = F.mse_loss(model(x)[0], x[:, 1:])
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    assert loss.item() < first / 2


def test_z_norm_spreads_actions_and_stays_causal():
    model = small(z_norm=True)
    x = torch.rand(16, 4, 3, 64, 64) * 2 - 1
    with torch.no_grad():
        model(x)  # en entraînement : z centré-réduit sur le batch, donc plusieurs actions
        assert model.actions(x).unique().numel() > 1
        model.eval()  # en évaluation : statistiques mémorisées, chaque clip traité seul, causalité conservée
        a = model.actions(x)
        x2 = x.clone()
        x2[:, 3] = 0
        assert torch.equal(model.actions(x2)[:, :2], a[:, :2])


def test_attention_pooling_shapes():
    m = LAM(dim=32, heads=2, enc_depth=1, dec_depth=1, T=3, size=16, patch=8, pool="attn", pos="sincos")
    x = torch.randn(4, 3, 3, 16, 16)
    x_hat, z, q = m(x)
    assert x_hat.shape == (4, 2, 3, 16, 16) and q.shape == (4, 2, 2)
