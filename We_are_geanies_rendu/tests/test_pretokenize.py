import h5py
import numpy as np
import torch

from geanies.data import Clips
from geanies.lam import LAM
from geanies.precompute_actions import precompute_actions
from geanies.pretokenize import TokenClips, pretokenize
from geanies.tokenizer import Tokenizer
from geanies.train import save


def make_tokens(tmp_path):
    """Mini-dataset de 2 parties de 6 images, tokenizer aléatoire (T = 4), pré-tokenisé dans t.h5."""
    rng = np.random.default_rng(0)
    with h5py.File(tmp_path / "d.h5", "w") as f:
        f["frames"] = rng.integers(0, 256, (12, 64, 64, 3), dtype=np.uint8)
        f["actions"] = rng.integers(0, 3, 12)
        f["episode"] = np.repeat([0, 1], 6)
        f.attrs["n_actions"] = 3
    config = dict(dim=32, heads=2, enc_depth=1, dec_depth=1, T=4)
    torch.manual_seed(0)
    model = Tokenizer(**config).eval()
    save(model, str(tmp_path), config, "tokenizer.pt")
    pretokenize(str(tmp_path / "tokenizer.pt"), str(tmp_path / "d.h5"), str(tmp_path / "t.h5"), batch=2, device="cpu")
    return model, Clips(str(tmp_path / "d.h5"), 4, "cpu")


def test_stored_tokens_match_tokenizer(tmp_path):
    model, clips = make_tokens(tmp_path)
    tc = TokenClips(str(tmp_path / "t.h5"), "cpu")
    assert tc.tokens.shape == (6, 4, 256)  # 3 débuts de clip valides par épisode, aucun à cheval
    tokens, actions, starts, latent = tc.sample(5)
    assert latent is None  # precompute_actions pas encore lancé
    x, a = clips.clip(starts)
    with torch.no_grad():
        assert torch.equal(model.tokens(x), tokens)
    assert torch.equal(a, actions)


def test_stored_latent_actions_match_lam(tmp_path):
    _, clips = make_tokens(tmp_path)
    config = dict(dim=32, heads=2, enc_depth=1, dec_depth=1, T=4)
    lam = LAM(**config).eval()
    save(lam, str(tmp_path), config, "lam.pt")
    conf = precompute_actions(str(tmp_path / "lam.pt"), str(tmp_path / "t.h5"), batch=2, device="cpu")
    assert conf.sum() == 6 * 3  # 6 clips × 3 transitions
    tc = TokenClips(str(tmp_path / "t.h5"), "cpu")
    _, _, starts, latent = tc.sample(5)
    with torch.no_grad():
        assert torch.equal(lam.actions(clips.clip(starts)[0]), latent)
