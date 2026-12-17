import torch
import torch.nn.functional as F

from geanies.dynamics import Dynamics, mask_tokens
from geanies.play import World, maskgit_sample
from geanies.tokenizer import Tokenizer
from geanies.train import optimizer


def test_maskgit_fills_everything_and_recovers_memorized_frame():
    torch.manual_seed(0)
    model = Dynamics(dim=32, heads=2, depth=1, T=4, P=16, codebook=10, n_actions=3)
    tokens, a = torch.randint(10, (4, 4, 16)), torch.randint(3, (4, 3))
    opt, sched = optimizer(model, 300, lr=3e-3)
    for _ in range(300):  # apprend ces 4 clips par cœur
        x, mask = mask_tokens(tokens, 10)
        loss = F.cross_entropy(model(x, a)[mask], tokens[mask])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    x = tokens.clone()
    x[:, -1] = 10
    out = maskgit_sample(model, x, a, steps=8, temperature=0.01)
    assert (out != 10).all() and out.max() < 10  # plus aucune case masquée
    assert (out == tokens[:, -1]).float().mean() > 0.9  # la génération en plusieurs passes retrouve l'image


def test_world_sliding_window():
    torch.manual_seed(0)
    dyn = Dynamics(dim=32, heads=2, depth=1, T=4, P=256, codebook=1000, n_actions=8).eval()
    tok = Tokenizer(dim=32, heads=2, enc_depth=1, dec_depth=1, T=4).eval()
    world = World(dyn, tok, torch.randint(1000, (1, 1, 256)), steps=3)
    for k in range(6):  # au-delà de T images : la fenêtre glisse
        img = world.step(k % 8)
    assert img.shape == (64, 64, 3) and 0 <= img.min() and img.max() <= 1
    assert world.tokens.shape == (1, 7, 256) and world.actions.shape == (1, 6)
