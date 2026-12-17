import torch

from geanies.dynamics import Dynamics
from geanies.evaluate import BACKGROUND, GREEN, GREEN_COLS, ORANGE, ORANGE_COLS, generate, paddle_moves, paddle_y, psnr_per_frame
from geanies.tokenizer import Tokenizer


def frame(green_row, orange_row):
    """Image Pong synthétique [3, 64, 64] dans [-1, 1] : fond, raquette verte en colonne 56, orange en colonne 7."""
    img = torch.tensor(BACKGROUND, dtype=torch.float)[:, None, None].repeat(1, 64, 64)
    img[:, green_row : green_row + 4, 56] = torch.tensor(GREEN, dtype=torch.float)[:, None]
    img[:, orange_row : orange_row + 4, 7] = torch.tensor(ORANGE, dtype=torch.float)[:, None]
    return img / 127.5 - 1


def test_paddle_detection_and_moves():
    a = torch.stack([frame(20, 40), frame(10, 40)])  # [N=2, 3, H, W]
    assert torch.allclose(paddle_y(a, GREEN, GREEN_COLS), torch.tensor([21.5, 11.5]))
    assert torch.allclose(paddle_y(a, ORANGE, ORANGE_COLS), torch.tensor([41.5, 41.5]))
    clip = torch.stack([frame(30, 40), frame(26, 40), frame(22, 41)])[None]  # [1, T=3, ...] : la verte monte de 8
    g, o = paddle_moves(clip, k=2)
    assert abs(g + 8) < 1e-4 and abs(o - 1) < 1e-4


def test_psnr_and_generate_shapes():
    real = torch.rand(2, 4, 3, 64, 64) * 2 - 1
    glob, mov = psnr_per_frame(real + 0.1, real)
    assert torch.allclose(glob, torch.full((4,), 10 * torch.log10(torch.tensor(400.0))), atol=1e-3)  # MSE = 0,01
    torch.manual_seed(0)
    dyn = Dynamics(dim=32, heads=2, depth=1, T=4, P=256, codebook=1000, n_actions=8).eval()
    tok = Tokenizer(dim=32, heads=2, enc_depth=1, dec_depth=1, T=4).eval()
    out = generate(dyn, tok, torch.randint(1000, (2, 1, 256)), torch.randint(8, (2, 3)), 4, steps=2)
    assert out.shape == (2, 4, 3, 64, 64) and out.abs().max() <= 1
