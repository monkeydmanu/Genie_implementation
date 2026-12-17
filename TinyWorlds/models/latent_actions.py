from models.utils import ModelType
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import math
from einops import rearrange, repeat, reduce
from models.st_transformer import STTransformer, PatchEmbedding
from models.fsq import FiniteScalarQuantizer

NUM_LATENT_ACTIONS_BINS = 2

class LatentActionsEncoder(nn.Module):
    def __init__(self, frame_size=(128, 128), patch_size=8, embed_dim=128, num_heads=8, 
                 hidden_dim=256, num_blocks=4, action_dim=3, spatial_pool=True):
        super().__init__()
        self.patch_embed = PatchEmbedding(frame_size, patch_size, embed_dim)
        self.transformer = STTransformer(embed_dim, num_heads, hidden_dim, num_blocks, causal=True)

        # spatial_pool: keep patch layout (project each patch to 4 dims, flatten) instead of a mean over patches,
        # which erases where things moved (e.g. the road shifting sideways when steering). False = original model.
        self.spatial_pool = spatial_pool
        num_patches = (frame_size[0] // patch_size) * (frame_size[1] // patch_size)
        feat_dim = 4 * num_patches if spatial_pool else embed_dim
        if spatial_pool:
            self.patch_proj = nn.Linear(embed_dim, 4)
        hidden = 64 if spatial_pool else 4 * action_dim

        # embeddings to discrete latent bottleneck actions
        self.action_head = nn.Sequential(
            nn.LayerNorm(feat_dim * 2),
            nn.Linear(feat_dim * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, action_dim)
        )

    def forward(self, frames):
        # frames: [B, T, C, H, W]
        batch_size, seq_len, C, H, W = frames.shape

        embeddings = self.patch_embed(frames)  # [B, T, P, E]
        transformed = self.transformer(embeddings)

        # TODO: try attention pooling + mean instead of mean + concat
        # mean pool over patches (since one action per frame)
        pooled = self.patch_proj(transformed).flatten(2) if self.spatial_pool else transformed.mean(dim=2)  # [B, T, F]

        # combine features from current and next frame
        actions = []
        for t in range(seq_len - 1):
            # concat current and next frame features
            combined = torch.cat([pooled[:, t], pooled[:, t+1]], dim=1)  # [B, F*2]
            action = self.action_head(combined)  # [B, A]
            actions.append(action)

        actions = torch.stack(actions, dim=1)  # [B, T-1, A]

        return actions

class LatentActionsDecoder(nn.Module):
    def __init__(self, frame_size=(128, 128), patch_size=8, embed_dim=128, num_heads=8,
                 hidden_dim=256, num_blocks=4, conditioning_dim=3):
        super().__init__()
        self.patch_embed = PatchEmbedding(frame_size, patch_size, embed_dim)
        self.transformer = STTransformer(embed_dim, num_heads, hidden_dim, num_blocks, causal=True, conditioning_dim=conditioning_dim)

        # embeddings to mixed frame output patches
        self.frame_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 3 * patch_size * patch_size),
            nn.Tanh()
        )

        self.frame_size = frame_size
        self.patch_size = patch_size
        self.num_patches = (frame_size[0] // patch_size) * (frame_size[1] // patch_size)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, embed_dim))

    def forward(self, frames, actions, training=True):
        # frames: [B, T, C, H, W]
        # actions: [B, T - 1, A]
        B, T, C, H, W = frames.shape
        frames = frames[:, :-1] # [B, T-1, C, H, W]
        video_embeddings = self.patch_embed(frames)  # [B, T-1, P, E]
        _, _, P, E = video_embeddings.shape

        # mask certain tokens from all frames except first frame
        # this strongly forces actions to contain most useful info (I recommend to keep based on experiments)
        if training and self.training:
            keep_rate = 0.0
            keep = (torch.rand(B, T-1, P, 1, device=frames.device) < keep_rate)
            keep[:, 0] = 1  # never mask first frame tokens (anchor) TODO: try rid of ablation
            video_embeddings = torch.where(
                keep, video_embeddings,
                self.mask_token.to(video_embeddings.dtype).expand_as(video_embeddings)
            )

        transformed = self.transformer(video_embeddings, conditioning=actions)  # [B, T-1, P, E]
        patches = self.frame_head(transformed)  # [B, T-1, P, 3 * S * S]
        patches = rearrange(
            patches, 'b t p (c p1 p2) -> b t c p p1 p2', c=3, p1=self.patch_size, p2=self.patch_size
        ) # [B, T-1, C, P, S, S]
        pred_frames = rearrange(
            patches, 'b t c (h w) p1 p2 -> b t c (h p1) (w p2)', h=H//self.patch_size, w=W//self.patch_size
        ) # [B, T-1, C, H, W]
        return pred_frames  # [B, T-1, C, H, W]

class LatentActionModel(nn.Module):
    def __init__(self, frame_size=(128, 128), n_actions=8, patch_size=8, embed_dim=128, 
                 num_heads=8, hidden_dim=256, num_blocks=4, spatial_pool=True):
        super().__init__()
        assert math.log(n_actions, NUM_LATENT_ACTIONS_BINS).is_integer(), f"n_actions must be a power of {NUM_LATENT_ACTIONS_BINS}"
        self.action_dim=int(math.log(n_actions, NUM_LATENT_ACTIONS_BINS))
        self.encoder = LatentActionsEncoder(frame_size, patch_size, embed_dim, num_heads, hidden_dim, num_blocks, action_dim=self.action_dim, spatial_pool=spatial_pool)
        self.quantizer = FiniteScalarQuantizer(latent_dim=self.action_dim, num_bins=NUM_LATENT_ACTIONS_BINS)
        self.decoder = LatentActionsDecoder(frame_size, patch_size, embed_dim, num_heads, hidden_dim, num_blocks, conditioning_dim=self.action_dim)
        self.entropy_lambda = 0.1  # weight of the code-usage entropy loss (prevents action collapse)

    def forward(self, frames):
        # frames: [B, T, C, H, W]

        # get quantized action latents
        action_latents = self.encoder(frames) # [B, T - 1, A]
        action_latents_quantized = self.quantizer(action_latents) # [B, T - 1, A]

        # decode to get predicted frames
        pred_frames = self.decoder(frames, action_latents_quantized, training=True)  # [B, T - 1, C, H, W]

        # reconstruction loss
        target_frames = frames[:, 1:]  # All frames except first [B, T - 1, C, H, W]
        # weight pixels that change between t and t+1: copying frame t then no longer pays, the decoder must use the action
        change = (target_frames - frames[:, :-1]).abs().mean(2, keepdim=True)  # [B, T-1, 1, H, W]
        weight = 1 + 10 * change / change.mean().clamp_min(1e-6)
        recon_loss = (weight * F.smooth_l1_loss(pred_frames, target_frames, reduction='none')).mean() / weight.mean()

        total_loss = recon_loss + self.entropy_lambda * self.code_entropy_loss(action_latents)

        return total_loss, pred_frames

    def code_entropy_loss(self, action_latents):
        # pre-quant variance did not stop collapse: values spread inside one FSQ bin still map to one code.
        # Instead: soft code distribution (2 bins: P(bit=1) = (tanh(z)+1)/2, exactly what FSQ rounds),
        # maximise batch entropy (use every action) and minimise per-sample entropy (confident codes).
        # Batch entropy is taken per time position: otherwise the encoder spends code bits on the pair's position.
        # Confidence via tanh alone pushed |z| to ~7 (tanh saturated, no gradient to the encoder); without it z sat at 0
        # (p=0.5 maximises batch entropy, codes = noise). Sharpened p is confident at |z|~1; L2 keeps z there.
        p1 = torch.sigmoid(6 * torch.tanh(action_latents.float()))  # [B, T-1, A]
        bits = (torch.arange(self.quantizer.codebook_size, device=p1.device)[:, None] >> torch.arange(self.action_dim, device=p1.device)) & 1  # [K, A]
        probs = torch.where(bits.bool(), p1[..., None, :], 1 - p1[..., None, :]).prod(-1)  # [B, T-1, K]
        entropy = lambda p: -(p * torch.log(p.clamp_min(1e-8))).sum(-1)
        return math.log(self.quantizer.codebook_size) - entropy(probs.mean(0)).mean() + entropy(probs).mean() + 0.1 * action_latents.float().pow(2).mean()

    def encode(self, frames):
        action_latents = self.encoder(frames)  # [B, T, A]
        action_latents_quantized = self.quantizer(action_latents) # [B, T, A]
        return action_latents_quantized
    
    @property
    def model_type(self) -> str:
        return ModelType.LatentActionModel