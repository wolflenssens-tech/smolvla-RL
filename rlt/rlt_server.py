"""GPU server: frozen SmolVLA + the RL head that learns after every episode. Use it INSTEAD of lerobot-policy-server.

  python rlt/rlt_server.py --config_path=configs/server/rlt-server.yaml

Run rlt_train_token.py once before. Everything is saved to output_dir after each episode; Ctrl+C is safe between
episodes, and starting again with the same output_dir continues where you stopped.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from rlt_agent import Agent
from rlt_link import serve
from rlt_vla import ServerConfig, SmolVLA, TokenAutoencoder, jpeg_to_tensor

from lerobot.configs import parser


class RLTServer:
    """mode: "train" = learn and explore, "eval" = use the learned head, "base" = plain SmolVLA (the baseline)."""

    def __init__(self, cfg: ServerConfig, vla=None, token: dict | None = None):
        self.cfg, rl = cfg, cfg.rl
        token = token or torch.load(cfg.token.path, map_location="cpu", weights_only=True)
        if token["vla"] != cfg.model:
            raise ValueError(f"the RL token was trained for {token['vla']}, not {cfg.model}: run rlt_train_token.py again")
        self.vla = vla or SmolVLA(cfg.model, cfg.task, cfg.device)
        if rl.overlap + rl.chunk > self.vla.horizon:
            raise ValueError("overlap + chunk is longer than the SmolVLA chunk")
        self.joint_names = token["joint_names"]
        self.encoder = TokenAutoencoder(*token["shape"]).to(cfg.device).eval().requires_grad_(False)
        self.encoder.load_state_dict(token["model"])
        self.agent = Agent(rl, token["shape"][0], token["joint_mean"], token["joint_std"], token["scale"], cfg.device)
        self.folder = Path(cfg.output_dir)
        if self.agent.load(self.folder):
            print(f"continuing {self.folder}: {len(self.agent.log)} episodes")
        self.parts: list[dict] = []

    def features(self, frames: list[dict], joints: np.ndarray, seed: int):
        """JPEG frames -> RL token and the part of the SmolVLA chunk that will be executed (degrees)."""
        images = {k: torch.stack([jpeg_to_tensor(f[k.removeprefix("observation.images.")]) for f in frames])
                  for k in self.vla.image_keys}
        tokens, chunk = self.vla(images, torch.from_numpy(joints), seed)
        L = self.cfg.rl.overlap
        return self.encoder.encode(tokens), chunk[:, L:L + self.cfg.rl.chunk]

    def handle(self, m: dict) -> dict:
        return getattr(self, "on_" + m["what"])(m)

    def on_hello(self, m: dict) -> dict:
        if m["joint_names"] != self.joint_names:
            raise ValueError(f"joint order differs: robot {m['joint_names']}, model {self.joint_names}")
        rl = self.cfg.rl
        cameras = [k.removeprefix("observation.images.") for k in self.vla.image_keys]
        return {"chunk": rl.chunk, "overlap": rl.overlap, "frame_stride": rl.frame_stride, "cameras": cameras,
                "task": self.cfg.task, "model": self.cfg.model, **self.summary()}

    def on_act(self, m: dict) -> dict:
        z, ref = self.features([m["images"]], m["joints"][None], m["seed"])
        if m["mode"] == "base":
            action = ref[0]
        else:
            joints, pending = (torch.from_numpy(m[k]).float().to(self.cfg.device)[None] for k in ("joints", "pending"))
            action = self.agent.act(z, joints, pending, ref, explore=m["mode"] == "train")
        return {"actions": action.float().cpu().numpy()}

    def on_frames(self, m: dict) -> dict:
        """The images of a finished episode arrive in parts; the first part clears leftovers."""
        if m["first"]:
            self.parts = []
        z, ref = [], []
        for i in range(0, len(m["frames"]), self.cfg.feature_batch):
            s = slice(i, i + self.cfg.feature_batch)
            out = self.features(m["images"][s], m["joints"][s], m["seed"])
            z.append(out[0].cpu())
            ref.append(out[1].float().cpu())
        self.parts.append({"frames": torch.from_numpy(m["frames"]), "z": torch.cat(z), "ref": torch.cat(ref)})
        return {}

    def on_finish(self, m: dict) -> dict:
        """Episode complete: build samples, learn, save."""
        ep = {k: torch.cat([p[k] for p in self.parts]) for k in ("frames", "z", "ref")} if self.parts else None
        self.parts = []
        human = bool(m["human"].any())
        samples = {}
        if ep is not None:
            ep |= {k: torch.from_numpy(m[k]) for k in ("joints", "sent", "human", "segment")}
            samples = self.agent.make_samples(ep | {"success": m["success"]})
        n = self.agent.add_episode(samples, m["success"], human)
        t0 = time.perf_counter()
        stats = self.agent.learn(min(n * self.cfg.rl.updates_per_sample, self.cfg.rl.max_updates))
        self.agent.save(self.folder, samples)
        out = {**self.summary(), **stats, "samples": n, "learn_s": time.perf_counter() - t0}
        with open(self.folder / "log.jsonl", "a") as f:
            f.write(json.dumps({"success": m["success"], "human": human, "seconds": m["seconds"], **out}) + "\n")
        print(out, flush=True)
        return out

    def summary(self) -> dict:
        log, rl = self.agent.log, self.cfg.rl
        if self.agent.warming_up:
            phase = f"warmup {len(log)}/{rl.warmup_episodes}: plain SmolVLA"
        elif not self.agent.actor_can_learn:
            phase = f"waiting: the head needs {rl.min_successes} successes and 1 fail before it changes anything"
        else:
            phase = "learning"
        return {"episodes": len(log), "phase": phase,
                "last20_success_without_help": sum(e["success"] and not e["human"] for e in log[-20:]),
                "last20": min(20, len(log))}


@parser.wrap()
def main(cfg: ServerConfig):
    server = RLTServer(cfg)
    size = {k: tuple(server.vla.policy.config.input_features[k].shape) for k in server.vla.image_keys}
    blank = {k: torch.zeros(1, *s, dtype=torch.uint8) for k, s in size.items()}
    for _ in range(3):  # the first GPU calls are slow
        t0 = time.perf_counter()
        server.encoder.encode(server.vla(blank, torch.zeros(1, server.vla.n_joints))[0]).sum().item()
    print(f"one SmolVLA call takes {(time.perf_counter() - t0) * 1000:.0f} ms")
    print(f"ready on {cfg.listen}. {server.summary()['phase']}", flush=True)
    try:
        serve(cfg.listen, server.handle)
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
