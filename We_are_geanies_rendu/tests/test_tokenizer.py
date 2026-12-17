import torch
import torch.nn.functional as F

from geanies.tokenizer import Tokenizer
from geanies.train import optimizer


def test_shapes_tokens_and_causality():
    torch.manual_seed(0)
    model = Tokenizer(dim=32, heads=2, enc_depth=1, dec_depth=1, T=4).eval()
    x = torch.rand(2, 4, 3, 64, 64) * 2 - 1
    with torch.no_grad():
        x_hat, q = model(x)
        idx = model.tokens(x)
        assert x_hat.shape == x.shape and q.shape == (2, 4, 256, 4)
        assert idx.shape == (2, 4, 256) and idx.max() < 1000
        assert torch.allclose(model.from_tokens(idx), x_hat, atol=1e-5)  # tokens entiers = code quantifié
        x2 = x.clone()
        x2[:, 2] = 0  # changer l'image 2 ne change pas les tokens des images 0 et 1
        assert torch.equal(model.tokens(x2)[:, :2], idx[:, :2])


def test_overfits_one_batch():
    torch.manual_seed(0)
    model = Tokenizer(dim=32, heads=2, enc_depth=1, dec_depth=1, T=2)
    x = torch.rand(2, 2, 3, 64, 64) * 2 - 1
    opt, sched = optimizer(model, 200, lr=3e-3)
    first = None
    for _ in range(200):
        loss = F.mse_loss(model(x)[0], x)
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    assert loss.item() < first / 2
