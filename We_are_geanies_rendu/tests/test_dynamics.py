import torch
import torch.nn.functional as F

from geanies.dynamics import Dynamics, mask_tokens
from geanies.train import optimizer


def small(**kw):
    torch.manual_seed(0)
    return Dynamics(dim=32, heads=2, depth=1, T=4, P=16, codebook=10, n_actions=3, **kw)


def test_masking_rate_and_first_frame():
    tokens = torch.randint(10, (64, 4, 16))
    x, mask = mask_tokens(tokens, 10)
    assert not mask[:, 0].any() and (x[:, 0] == tokens[:, 0]).all()  # image 1 jamais masquée
    assert (x[mask] == 10).all() and torch.equal(x[~mask], tokens[~mask])
    rate = mask[:, 1:].float().mean((1, 2))
    assert rate.min() > 0.35 and rate.mean() > 0.6  # taux entre 0,5 et 1 (à l'échantillonnage près)


def test_causality_and_action_effect():
    for adaln in (False, True):
        model = small(adaln=adaln).eval()
        if adaln:  # AdaLN-Zero part de l'identité : on perturbe pour que l'action ait un effet
            for blk in model.transformer.blocks:
                torch.nn.init.normal_(blk.ada[1].weight, std=0.1)
        tokens, a = torch.randint(10, (2, 4, 16)), torch.randint(3, (2, 3))
        a2 = a.clone()
        a2[:, 2] = (a[:, 2] + 1) % 3  # change l'action qui mène à l'image 3
        with torch.no_grad():
            y, y2 = model(tokens, a), model(tokens, a2)
        assert torch.allclose(y[:, :3], y2[:, :3], atol=1e-5)  # images 0..2 : rien ne change
        assert not torch.allclose(y[:, 3], y2[:, 3])  # image 3 : l'action compte
        assert model(tokens, None).shape == (2, 4, 16, 10)  # mode sans action


def test_overfits_one_batch():
    model = small()
    tokens, a = torch.randint(10, (4, 4, 16)), torch.randint(3, (4, 3))
    opt, sched = optimizer(model, 300, lr=3e-3)
    for _ in range(300):
        x, mask = mask_tokens(tokens, 10)
        loss = F.cross_entropy(model(x, a)[mask], tokens[mask])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    x = tokens.clone()
    x[:, -1] = 10
    with torch.no_grad():
        acc = (model(x, a)[:, -1].argmax(-1) == tokens[:, -1]).float().mean()
    assert acc > 0.9  # image 4 entièrement masquée, retrouvée par cœur


def test_clean_past_keeps_frames_before_the_cut():
    torch.manual_seed(0)
    tokens = torch.zeros(64, 8, 16, dtype=torch.long)
    _, mask = mask_tokens(tokens, 10, clean_past=1.0)
    frames = mask.any(2)  # [B, T] : image masquée
    assert not frames[:, 0].any()
    first = frames.float().argmax(1)
    assert all(frames[b, first[b]:].all() for b in range(64))  # rien de masqué avant la coupure, tout après


def test_sincos_positions_neighbours():
    from geanies.blocks import sincos_2d
    pos = sincos_2d(16, 8)  # grille 4x4
    assert pos.shape == (16, 8)
    d = lambda i, j: (pos[i] - pos[j]).norm()
    assert torch.isclose(d(0, 1), d(0, 4))  # voisin de droite et voisin du dessous à la même distance
    assert d(0, 1) < d(0, 2)
    m = Dynamics(dim=32, heads=2, depth=1, T=3, P=16, codebook=10, n_actions=2, pos="sincos")
    assert m(torch.zeros(2, 3, 16, dtype=torch.long)).shape == (2, 3, 16, 10)
    assert "transformer.pos_p" not in m.state_dict()
