"""Frozen SmolVLA plus the RL-token encoder (arXiv 2604.23073), and the settings of the server yaml."""
import math
from dataclasses import dataclass, field

import torch
from rlt_agent import RLConfig
from torch import Tensor, nn


@dataclass
class TokenConfig:
    path: str = "outputs/rlt/token.pt"  # written by rlt_train_token.py, read by rlt_server.py
    dataset: str = "wolfL/bimanual_block_stacking_v5"
    dataset_root: str | None = None
    every_nth_frame: int = 5
    holdout_episodes: int = 12  # not trained on; used for the check at the end
    steps: int = 5000
    batch_size: int = 32
    lr: float = 1e-4
    layers: int = 4
    workers: int = 4


@dataclass
class ServerConfig:
    model: str = "wolfL/bimanual_smolvla_v3"
    task: str = "Place a block in front, then stack another block on top of it"
    device: str = "cuda"
    listen: str = "tcp/127.0.0.1:7447"
    output_dir: str = "outputs/rlt/run1"  # one folder per run; start again with the same folder to continue
    feature_batch: int = 16
    token: TokenConfig = field(default_factory=TokenConfig)
    rl: RLConfig = field(default_factory=RLConfig)


class TokenAutoencoder(nn.Module):
    """Compresses SmolVLA's image tokens (B,M,D) to one RL token (B,D). The decoder is only needed for training."""

    def __init__(self, dim: int, n_tokens: int, layers: int = 4, heads: int = 8):
        super().__init__()
        def stack():
            layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0, batch_first=True, norm_first=True)
            return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.pos = nn.Parameter(torch.randn(1, n_tokens + 1, dim) * 0.02)
        self.rl_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.encoder, self.decoder, self.out = stack(), stack(), nn.Linear(dim, dim)

    def encode(self, tokens: Tensor) -> Tensor:
        x = torch.cat([self.norm(tokens.float()), self.rl_token.expand(len(tokens), -1, -1)], 1)
        return self.norm(self.encoder(x + self.pos)[:, -1])

    def loss(self, tokens: Tensor) -> Tensor:
        """Rebuild every token from the RL token and the tokens before it."""
        target = self.norm(tokens.float())
        x = torch.cat([self.encode(tokens)[:, None], target[:, :-1]], 1) + self.pos[:, :-1]
        mask = nn.Transformer.generate_square_subsequent_mask(x.shape[1], device=x.device)
        return ((self.out(self.decoder(x, mask=mask, is_causal=True)) - target) ** 2).mean()


class SmolVLA:
    """Images + joints -> image tokens and an action chunk in degrees. Weights never change."""

    def __init__(self, repo: str, task: str, device: str):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        cfg = PreTrainedConfig.from_pretrained(repo)
        cfg.device = device
        self.task, self.device = task, device
        self.policy = SmolVLAPolicy.from_pretrained(repo, config=cfg).to(device).eval().requires_grad_(False)
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=repo, preprocessor_overrides={"device_processor": {"device": device}})
        self.image_keys = list(cfg.image_features)
        self.horizon, self.max_action_dim = cfg.chunk_size, cfg.max_action_dim
        self.n_joints = cfg.action_feature.shape[0]
        self._captured: list[Tensor] = []
        vlm = self.policy.model.vlm_with_expert
        original = vlm.forward

        def forward(*args, **kwargs):  # LeRobot throws the image tokens away; keep them
            out = original(*args, **kwargs)
            if kwargs["inputs_embeds"][1] is None:
                self._captured.append(out[0][0])
            return out

        vlm.forward = forward

    def noise(self, seed: int) -> Tensor:
        """Same seed = same SmolVLA chunk for the same observation (one seed per episode keeps chunks consistent)."""
        g = torch.Generator().manual_seed(seed)
        return torch.randn(1, self.horizon, self.max_action_dim, generator=g)

    @torch.no_grad()
    def __call__(self, images: dict[str, Tensor], joints: Tensor, seed: int = 0) -> tuple[Tensor, Tensor]:
        """images: name -> (B,3,H,W) uint8; joints (B,J) degrees -> tokens (B,M,D), chunk (B,horizon,J) degrees."""
        B = len(joints)
        batch = {k: v.float() / 255.0 for k, v in images.items()}
        batch = self.pre({**batch, "observation.state": joints.float(), "task": [self.task] * B})
        self._captured.clear()
        actions = self.policy.predict_action_chunk(batch, noise=self.noise(seed).expand(B, -1, -1).clone())
        prefix = self._captured.pop()
        n_text = batch["observation.language.tokens"].shape[1]
        tokens = prefix[:, : prefix.shape[1] - n_text - 1]  # order is images, text, joints
        return tokens, self.post(actions).to(self.device)


def jpeg_to_tensor(data: bytes) -> Tensor:
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)


def ridge_r2(x: Tensor, y: Tensor, x_test: Tensor, y_test: Tensor, lam: float = 10.0) -> float:
    """How well a linear model predicts y from x on held-out data (1 = perfect, 0 = no better than the mean)."""
    mx, sx, my = x.mean(0), x.std(0) + 1e-6, y.mean(0)
    a = ((x - mx) / sx).double()
    w = torch.linalg.solve(a.T @ a + lam * math.sqrt(len(a)) * torch.eye(a.shape[1], dtype=a.dtype, device=a.device),
                           a.T @ (y - my).double())
    err = (((x_test - mx) / sx).double() @ w + my - y_test) ** 2
    return float(1 - err.sum() / ((y_test - y_test.mean(0)) ** 2).sum())
