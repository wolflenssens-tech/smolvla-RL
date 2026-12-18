"""The RL head: a small actor that edits SmolVLA's action chunk, two critics, and the replay buffer (TD3).

Based on "RL Token" (arXiv 2604.23073). Two deliberate differences, both so the robot starts out exactly as SmolVLA:
  - the actor outputs an EDIT in degrees (limited to max_edit_deg) that is added to SmolVLA's chunk, starting at zero;
    the paper's actor outputs the whole chunk;
  - a human correction is the target for that edit, so the actor learns to move from SmolVLA's action to yours.

Shapes: B batch, C chunk steps, J joints. "rel" = (joint target - joints at observation time) / scale per joint.
"""
import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn


@dataclass
class RLConfig:
    chunk: int = 10  # actions per decision (0.33 s at 30 fps)
    overlap: int = 6  # the observation is taken this many steps before the chunk starts (covers the server delay)
    frame_stride: int = 2  # learn from every Nth frame; must divide chunk
    warmup_episodes: int = 10  # first runs: plain SmolVLA, only fills the buffer and trains the critics
    min_successes: int = 3  # the actor does not change before this many successes (and one fail) are in the buffer
    max_edit_deg: float = 5.0  # the head can never move a joint target further than this from SmolVLA's
    noise_deg: float = 1.0  # exploration, constant within a chunk so the arms do not shake
    beta: float = 1.0  # pull towards SmolVLA (or towards your correction); higher = more careful
    gamma: float = 0.998  # discount per step; 0.998^450 = 0.4, so the reward reaches the start of a 15 s run
    updates_per_sample: int = 5  # critic updates per new sample in an episode
    max_updates: int = 2000  # upper limit per episode, keeps the reset pause short
    actor_every: int = 2
    batch_size: int = 256
    hidden: int = 256
    lr: float = 3e-4
    tau: float = 0.005

    def __post_init__(self):
        if self.chunk % self.frame_stride:
            raise ValueError("frame_stride must divide chunk")
        if not 0 <= self.overlap < self.chunk:
            raise ValueError("overlap must be between 0 and chunk - 1")


def mlp(n_in: int, hidden: int, n_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.LayerNorm(hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Linear(hidden, n_out))


class Agent:
    def __init__(self, cfg: RLConfig, token_dim: int, joint_mean: Tensor, joint_std: Tensor, scale: Tensor, device="cpu"):
        self.cfg, self.device = cfg, torch.device(device)
        self.joint_mean, self.joint_std, self.scale = (t.float().to(self.device) for t in (joint_mean, joint_std, scale))
        self.J = len(scale)
        n_act = cfg.chunk * self.J
        self.n_x = token_dim + self.J + cfg.overlap * self.J
        self.actor = mlp(self.n_x + n_act, cfg.hidden, n_act).to(self.device)
        nn.init.zeros_(self.actor[-1].weight)  # edit = 0: the first policy is exactly SmolVLA
        nn.init.zeros_(self.actor[-1].bias)
        self.critics = nn.ModuleList(mlp(self.n_x + n_act, cfg.hidden, 1) for _ in range(2)).to(self.device)
        self.actor_t, self.critics_t = copy.deepcopy(self.actor), copy.deepcopy(self.critics)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.opt_critic = torch.optim.Adam(self.critics.parameters(), lr=cfg.lr)
        self.episodes: list[dict] = []  # one dict of tensors per episode
        self.log: list[dict] = []  # one line per episode: success, human
        self.updates = 0

    # ---- inputs -------------------------------------------------------------------------------------------------
    def rel(self, target: Tensor, joints: Tensor) -> Tensor:  # (B,K,J), (B,J) -> (B,K,J)
        return (target - joints[:, None]) / self.scale

    def state(self, z: Tensor, joints: Tensor, pending: Tensor) -> Tensor:
        """RL token + joints + the actions that are already committed before this chunk starts."""
        return torch.cat([z, (joints - self.joint_mean) / self.joint_std, self.rel(pending, joints).flatten(1)], -1)

    def edit(self, actor: nn.Module, x: Tensor, ref: Tensor) -> Tensor:
        """Edit in degrees, (B,C,J). ref is the SmolVLA chunk in rel units."""
        out = actor(torch.cat([x, ref.flatten(1)], -1)).view(-1, self.cfg.chunk, self.J)
        return torch.tanh(out) * self.cfg.max_edit_deg

    @staticmethod
    def q(critics: nn.ModuleList, x: Tensor, action: Tensor) -> Tensor:  # -> (2,B)
        xa = torch.cat([x, action.flatten(1)], -1)
        return torch.stack([c(xa).squeeze(-1) for c in critics])

    # ---- acting -------------------------------------------------------------------------------------------------
    @property
    def warming_up(self) -> bool:
        return len(self.log) < self.cfg.warmup_episodes

    @property
    def actor_can_learn(self) -> bool:
        wins = sum(e["success"] for e in self.log)
        return not self.warming_up and wins >= self.cfg.min_successes and wins < len(self.log)

    @torch.no_grad()
    def act(self, z: Tensor, joints: Tensor, pending: Tensor, ref_abs: Tensor, explore: bool) -> Tensor:
        """One chunk of joint targets in degrees, (C,J). Inputs have batch size 1."""
        if explore and self.warming_up:
            return ref_abs[0]
        edit = self.edit(self.actor, self.state(z, joints, pending), self.rel(ref_abs, joints))
        if explore:
            edit = edit + torch.randn(1, 1, self.J, device=self.device) * self.cfg.noise_deg
        return (ref_abs + edit.clamp(-self.cfg.max_edit_deg, self.cfg.max_edit_deg))[0]

    # ---- learning -----------------------------------------------------------------------------------------------
    def make_samples(self, ep: dict) -> dict:
        """Turn one recorded episode into training samples.

        ep: joints (T,J), sent (T,J), human (T,), segment (T,), success bool, frames (N,) step index of each image,
            z (N,D), ref (N,C,J) absolute SmolVLA chunk for steps frame+overlap ... frame+overlap+C-1.
        A sample starts at a frame t and covers the actions really sent at t+overlap ... t+overlap+C-1. It never
        crosses a takeover or pause (segment change). The reward only exists at the end of the episode."""
        C, L, g = self.cfg.chunk, self.cfg.overlap, self.cfg.gamma
        joints, sent, seg, human = ep["joints"], ep["sent"], ep["segment"], ep["human"]
        T = len(joints)
        row = {int(t): i for i, t in enumerate(ep["frames"])}
        cols = {k: [] for k in ("i", "j", "pending", "next_pending", "action", "reward", "cont", "human")}
        for t, i in row.items():
            last = t + L + C  # first step after this chunk
            terminal = last >= T
            if t + L >= T or (not terminal and t + C not in row):
                continue
            stop = T if terminal else last
            if (seg[t:stop] != seg[t]).any():
                continue
            action = sent[t + L:stop]
            if terminal:  # the run ended inside this chunk: repeat the last action
                action = torch.cat([action, action[-1:].expand(last - T, -1)])
            cols["i"].append(i)
            cols["j"].append(i if terminal else row[t + C])
            cols["pending"].append(sent[t:t + L])
            cols["next_pending"].append(sent[t:t + L] if terminal else sent[t + C:t + C + L])
            cols["action"].append(action)
            cols["reward"].append(g ** (T - 1 - t) if terminal and ep["success"] else 0.0)
            cols["cont"].append(0.0 if terminal else g ** C)
            cols["human"].append(float(human[t + L]))
        if not cols["i"]:
            return {}
        i, j = torch.tensor(cols["i"]), torch.tensor(cols["j"])
        frames = ep["frames"].long()
        qi, qj = joints[frames[i]], joints[frames[j]]
        d = self.device
        mv = lambda t: t.float().to(d)  # noqa: E731
        qi, qj, action, ref = mv(qi), mv(qj), mv(torch.stack(cols["action"])), mv(ep["ref"][i])
        is_human = torch.tensor(cols["human"], device=d)
        limit = self.cfg.max_edit_deg
        return {
            "x": self.state(mv(ep["z"][i]), qi, mv(torch.stack(cols["pending"]))),
            "ref": self.rel(ref, qi),
            "action": self.rel(action, qi),
            "target_edit": (action - ref).clamp(-limit, limit) * is_human[:, None, None],  # SmolVLA steps: no edit
            "reward": torch.tensor(cols["reward"], device=d),
            "cont": torch.tensor(cols["cont"], device=d),
            "next_x": self.state(mv(ep["z"][j]), qj, mv(torch.stack(cols["next_pending"]))),
            "next_ref": self.rel(mv(ep["ref"][j]), qj),
        }

    def add_episode(self, samples: dict, success: bool, human: bool) -> int:
        if samples:
            self.episodes.append(samples)
        self.log.append({"success": bool(success), "human": bool(human)})
        return len(samples["reward"]) if samples else 0

    def learn(self, n_updates: int) -> dict:
        if not self.episodes or n_updates <= 0:
            return {}
        cfg, data = self.cfg, {k: torch.cat([e[k] for e in self.episodes]) for k in self.episodes[0]}
        n, train_actor = len(data["reward"]), self.actor_can_learn
        stats = {}
        for step in range(n_updates):
            b = {k: v[idx] for idx in [torch.randint(n, (cfg.batch_size,), device=self.device)] for k, v in data.items()}
            with torch.no_grad():
                edit = self.edit(self.actor_t, b["next_x"], b["next_ref"])
                edit = edit + (torch.randn_like(edit) * 0.1).clamp(-0.3, 0.3) * cfg.max_edit_deg
                edit = edit.clamp(-cfg.max_edit_deg, cfg.max_edit_deg)
                q_next = self.q(self.critics_t, b["next_x"], b["next_ref"] + edit / self.scale).min(0).values
                target = (b["reward"] + b["cont"] * q_next).clamp(0.0, 1.0)
            loss_q = ((self.q(self.critics, b["x"], b["action"]) - target) ** 2).mean()
            self.opt_critic.zero_grad()
            loss_q.backward()
            self.opt_critic.step()
            stats["critic_loss"] = loss_q
            if step % cfg.actor_every == 0:
                if train_actor:
                    edit = self.edit(self.actor, b["x"], b["ref"])
                    q = self.q(self.critics, b["x"], b["ref"] + edit / self.scale)[0]
                    away = (((edit - b["target_edit"]) / cfg.max_edit_deg) ** 2).mean()
                    loss_pi = -q.mean() / q.abs().mean().clamp(min=0.05).detach() + cfg.beta * away
                    self.opt_actor.zero_grad()
                    loss_pi.backward()
                    self.opt_actor.step()
                    stats["mean_edit_deg"] = edit.abs().mean()
                with torch.no_grad():
                    for net, net_t in ((self.actor, self.actor_t), (self.critics, self.critics_t)):
                        for p, p_t in zip(net.parameters(), net_t.parameters(), strict=True):
                            p_t.lerp_(p, cfg.tau)
            self.updates += 1
        return {k: float(v.detach()) for k, v in stats.items()}

    # ---- saving -------------------------------------------------------------------------------------------------
    NETS = ("actor", "critics", "actor_t", "critics_t", "opt_actor", "opt_critic")

    def save(self, folder: Path, samples: dict | None = None) -> None:
        """agent.pt = networks and log; episodes/NNNNN.pt = samples. Together they allow an exact restart."""
        folder = Path(folder)
        (folder / "episodes").mkdir(parents=True, exist_ok=True)
        if samples:
            torch.save({k: v.cpu() for k, v in samples.items()}, folder / "episodes" / f"{len(self.log):05d}.pt")
        tmp = folder / "agent.tmp"
        torch.save({"nets": {n: getattr(self, n).state_dict() for n in self.NETS}, "log": self.log,
                    "updates": self.updates, "n_x": self.n_x}, tmp)
        tmp.replace(folder / "agent.pt")

    def load(self, folder: Path) -> bool:
        folder = Path(folder)
        if not (folder / "agent.pt").exists():
            return False
        saved = torch.load(folder / "agent.pt", map_location=self.device, weights_only=True)
        if saved["n_x"] != self.n_x:
            raise ValueError(f"{folder} was made with another chunk/overlap/token size; use a new output_dir")
        for n in self.NETS:
            getattr(self, n).load_state_dict(saved["nets"][n])
        self.log, self.updates = saved["log"], saved["updates"]
        files = sorted((folder / "episodes").glob("*.pt"))
        files = [f for f in files if int(f.stem) <= len(self.log)]  # a crash between the two saves leaves one extra
        self.episodes = [torch.load(f, map_location=self.device, weights_only=True) for f in files]
        return True
