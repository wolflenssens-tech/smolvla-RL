"""Step 1, once per SmolVLA model, on the GPU server: train the RL token on your demonstrations.

  python rlt/rlt_train_token.py --config_path=configs/server/rlt-server.yaml

It also stores the joint statistics of the demonstrations. SmolVLA itself is not changed.
"""
from pathlib import Path

import numpy as np
import torch
from rlt_vla import ServerConfig, SmolVLA, TokenAutoencoder, ridge_r2

from lerobot.configs import parser


def joint_stats(state: torch.Tensor, action: torch.Tensor, episode: torch.Tensor, reach: int, overlap: int) -> dict:
    """Mean/std per joint, and the typical size of (joint target - joint position) within one action chunk."""
    moves = [(action[k:] - state[: len(state) - k])[episode[k:] == episode[: len(state) - k]] for k in range(overlap, reach)]
    return {"joint_mean": state.mean(0), "joint_std": state.std(0).clamp(min=1.0),
            "scale": torch.cat(moves).std(0).clamp(min=1.0)}


@parser.wrap()
def main(cfg: ServerConfig):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    tc, dev = cfg.token, cfg.device
    torch.manual_seed(0)
    data = LeRobotDataset(tc.dataset, root=tc.dataset_root)
    columns = data.hf_dataset.with_format("numpy")
    state, action = (torch.from_numpy(np.stack(columns[k][:])).float() for k in ("observation.state", "action"))
    episode = torch.from_numpy(np.asarray(columns["episode_index"][:]))
    stats = joint_stats(state, action, episode, cfg.rl.overlap + cfg.rl.chunk, cfg.rl.overlap)
    names = data.meta.features["action"]["names"]
    print("typical move per chunk (deg):", {n: round(float(s), 1) for n, s in zip(names, stats["scale"], strict=True)})

    vla = SmolVLA(cfg.model, cfg.task, dev)
    frames = list(range(0, len(data), tc.every_nth_frame))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, frames), batch_size=cfg.feature_batch,
                                         num_workers=tc.workers)
    tokens = []
    for n, b in enumerate(loader):
        images = {k: (b[k] * 255).round().to(torch.uint8) for k in vla.image_keys}
        tokens.append(vla(images, b["observation.state"])[0].half().cpu())
        if n % 20 == 0:
            print(f"reading demonstrations {min((n + 1) * cfg.feature_batch, len(frames))}/{len(frames)}", flush=True)
    tokens = torch.cat(tokens)
    ep = episode[frames]
    held = ep > int(episode.max()) - tc.holdout_episodes
    train = tokens[~held]

    model = TokenAutoencoder(tokens.shape[-1], tokens.shape[1], tc.layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr)
    for step in range(tc.steps):
        loss = model.loss(train[torch.randint(len(train), (tc.batch_size,))].to(dev))
        opt.zero_grad()
        loss.backward()
        nn_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0 or step == tc.steps - 1:
            print(f"step {step}/{tc.steps} loss {loss.item():.4f} grad {nn_norm.item():.2f}", flush=True)

    Path(tc.path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "shape": [tokens.shape[-1], tokens.shape[1], tc.layers],
                "vla": cfg.model, "joint_names": list(names), **stats}, tc.path)

    model.eval()
    with torch.no_grad():
        z = torch.cat([model.encode(t.to(dev)) for t in tokens.split(64)])
        mean = torch.cat([model.norm(t.to(dev).float()).mean(1) for t in tokens.split(64)])
    last = torch.zeros(int(episode.max()) + 1).index_reduce(0, episode, torch.arange(len(episode)).float(), "amax")
    left = ((last[episode] - torch.arange(len(episode))) / data.fps)[frames][:, None].to(dev)
    q, h = state[frames].to(dev), held.to(dev)
    print("\nCheck on demonstrations the token was not trained on (1 = perfect, 0 = useless):")
    for name, y in (("joint positions", q), ("time left in the episode", left)):
        print(f"  {name:26} RL token {ridge_r2(z[~h], y[~h], z[h], y[h]):5.2f}   "
              f"plain average {ridge_r2(mean[~h], y[~h], mean[h], y[h]):5.2f}")
    print("The RL token should be at least about as good as the plain average. Saved:", tc.path)


if __name__ == "__main__":
    main()
