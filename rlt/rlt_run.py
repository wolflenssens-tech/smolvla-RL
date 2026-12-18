"""Run the robot with SmolVLA + the RL head and learn from every run. Runs on the laptop.

  python rlt/rlt_run.py --config_path=configs/robot/SO-101.rlt.yaml
  python rlt/rlt_run.py --config_path=configs/robot/SO-101.rlt.yaml --mode=base     (plain SmolVLA, no learning)
  python rlt/rlt_run.py --config_path=configs/robot/SO-101.rlt.yaml --mode=eval     (learned head, no learning)

Loop: run -> you press enter (success) or backspace (fail) -> arms drive to the base position -> 6 s to reset the blocks while the server learns -> next run.
Keys: see rlt_takeover.py.
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from rlt_link import Client
from rlt_takeover import Keyboard, Phase, Takeover

from lerobot.cameras import opencv  # noqa: F401  (registers the camera type)
from lerobot.configs import parser
from lerobot.robots import RobotConfig, bi_so_follower  # noqa: F401
from lerobot.teleoperators import TeleoperatorConfig, bi_so_leader  # noqa: F401
from lerobot.utils.robot_utils import precise_sleep


@dataclass
class RunConfig:
    robot: RobotConfig
    teleop: TeleoperatorConfig | None = None  # leader arms; leave out to run without takeover
    server: str = "tcp/127.0.0.1:7447"
    mode: str = "train"  # train, eval or base
    fps: int = 30
    reset_s: float = 6.0
    max_episode_s: float = 45.0  # no key pressed before this: counts as a fail
    blend_steps: int = 3  # smooth the first steps of every new chunk
    handover_s: float = 2.0
    base_position: list[float] | None = None  # 12 joint values to drive to before every run; leave out to stay in place
    base_speed: float = 60.0  # degrees per second for that move

    def __post_init__(self):
        if self.mode not in ("train", "eval", "base"):
            raise ValueError("mode must be train, eval or base")


def to_jpeg(img: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


class Runner:
    def __init__(self, cfg: RunConfig, robot, takeover: Takeover, keys: Keyboard, client):
        self.cfg, self.robot, self.takeover, self.keys, self.client = cfg, robot, takeover, keys, client
        self.names = list(robot.action_features)
        self.info = client.ask("hello", timeout=10.0, joint_names=self.names)
        self.C, self.L, self.stride = (self.info[k] for k in ("chunk", "overlap", "frame_stride"))
        self.pool = ThreadPoolExecutor(6)  # JPEG encoding and requests, so the 30 fps loop does not wait
        self.ask_pool = ThreadPoolExecutor(1)
        self.learn_pool = ThreadPoolExecutor(1)

    # ---- robot --------------------------------------------------------------------------------------------------
    def observe(self) -> tuple[np.ndarray, dict]:
        for attempt in range(5):  # a USB camera can stall for a moment; retry with a fresh image
            try:
                raw = self.robot.get_observation()
                break
            except TimeoutError:
                if attempt == 4:
                    raise
                logging.warning("camera image too old, trying again")
                time.sleep(0.2)
        return np.array([raw[j] for j in self.names], np.float32), {c: raw[c] for c in self.info["cameras"]}

    def send(self, action: np.ndarray) -> np.ndarray:
        """Returns the action after the joint limit: that is what the robot really did, so that is what we learn from."""
        sent = self.robot.send_action({j: float(v) for j, v in zip(self.names, action, strict=True)})
        return np.array([sent[j] for j in self.names], np.float32)

    def request(self, jpegs: dict, joints: np.ndarray, pending: np.ndarray, seed: int) -> np.ndarray:
        images = {c: f.result() for c, f in jpegs.items()}
        return self.client.ask("act", images=images, joints=joints, pending=pending, seed=seed,
                               mode=self.cfg.mode)["actions"]

    # ---- one run ------------------------------------------------------------------------------------------------
    def episode(self, seed: int) -> dict | None:
        """Runs until a key or the time limit. Returns the recording, or None for quit."""
        cfg, C, L = self.cfg, self.C, self.L
        rec = {k: [] for k in ("joints", "sent", "human", "segment")}
        frames: list[tuple[int, dict]] = []
        segment, k, late, result = 0, 0, 0, None  # k = steps since this policy segment started
        queue: list[np.ndarray] = []
        reply = None
        self.keys.take()  # forget keys pressed during the reset
        while result is None:
            t0 = time.perf_counter()
            joints, cams = self.observe()
            for e in self.keys.take():
                if e == "quit":
                    return None
                if e in ("success", "fail"):
                    result = e
                elif self.takeover.event(e, joints):
                    segment, k, queue, reply = segment + 1, 0, [], None
                    joints, cams = self.observe()  # the handover took time
            if result is None and len(rec["sent"]) / cfg.fps >= cfg.max_episode_s:  # pauses do not count
                print("  time limit: counted as a fail")
                result = "fail"
            if result is not None:
                break
            if self.takeover.phase is Phase.PAUSED:
                precise_sleep(1 / cfg.fps)
                continue

            t = len(rec["sent"])
            need_image = cfg.mode == "train" and t % self.stride == 0
            human = self.takeover.phase is Phase.HUMAN
            ask = not human and k % C == 0
            jpegs = {c: self.pool.submit(to_jpeg, img) for c, img in cams.items()} if need_image or ask else None
            if need_image:
                frames.append((t, jpegs))
            if human:
                action = self.takeover.leader()
            else:
                if k == 0:  # nothing planned yet: hold still for `overlap` steps while the server thinks
                    queue = [joints] * L
                if ask:
                    reply = self.ask_pool.submit(self.request, jpegs, joints, np.array(queue[:L], np.float32).reshape(L, -1), seed)
                if not queue:
                    late += not reply.done()
                    chunk, before = reply.result(), rec["sent"][-1] if k else joints
                    for i in range(min(cfg.blend_steps, C)):
                        w = (i + 1) / (cfg.blend_steps + 1)
                        chunk[i] = (1 - w) * before + w * chunk[i]
                    queue = list(chunk)
                action = queue.pop(0)
                k += 1
            sent = self.send(action)
            for name, v in (("joints", joints), ("sent", sent), ("human", human), ("segment", segment)):
                rec[name].append(v)
            precise_sleep(max(1 / cfg.fps - (time.perf_counter() - t0), 0.0))
        self.takeover.release()
        seconds = len(rec["sent"]) / cfg.fps
        if late:
            print(f"  the arms waited for the server {late} times; if this happens often, raise rl.overlap in the server yaml")
        return {"success": result == "success", "seconds": seconds, "frames": frames, "seed": seed,
                **{n: np.array(v) for n, v in rec.items()}}

    def learn(self, ep: dict) -> dict:
        """Send the finished run to the server and wait until it has learned from it."""
        for i in range(0, len(ep["frames"]), 32):
            part = ep["frames"][i:i + 32]
            idx = np.array([t for t, _ in part], np.int64)
            self.client.ask("frames", timeout=120.0, first=i == 0, frames=idx, joints=ep["joints"][idx], seed=ep["seed"],
                            images=[{c: f.result() for c, f in jpegs.items()} for _, jpegs in part])
        return self.client.ask("finish", timeout=600.0, **{k: v for k, v in ep.items() if k not in ("frames", "seed")})

    # ---- the loop -----------------------------------------------------------------------------------------------
    def move(self, target: np.ndarray) -> bool:
        """Straight line in joint space at base_speed. Returns False if you pressed quit: the arms stop right there."""
        start = self.observe()[0]
        steps = int(np.ceil(np.abs(target - start).max() / self.cfg.base_speed * self.cfg.fps))
        for i in range(1, steps + 1):
            if "quit" in self.keys.take():
                return False
            t0 = time.perf_counter()
            self.send(start + (target - start) * i / steps)
            precise_sleep(max(1 / self.cfg.fps - (time.perf_counter() - t0), 0.0))
        return True

    def go_to_base(self) -> bool:
        """Open the grippers, lift the arms off the table, then fold back to the base position."""
        if self.cfg.base_position is None:
            return True
        base = np.array(self.cfg.base_position, np.float32)
        if len(base) != len(self.names):
            raise ValueError(f"base_position needs {len(self.names)} values, got {len(base)}")
        now = self.observe()[0]
        if np.abs(now - base).max() < 5:
            return True
        print("  arms drive to the base position: hands off (esc = stop)", flush=True)
        opened = now.copy()
        for i, name in enumerate(self.names):
            if name.endswith("gripper.pos") and abs(now[i] - base[i]) > 5:  # it may hold a block
                opened[i] = min(now[i] + 25, 100)
        lifted = opened.copy()
        for i, name in enumerate(self.names):
            if name.endswith("shoulder_lift.pos"):
                lifted[i] += np.clip(base[i] - now[i], -30, 30)
        return self.move(opened) and self.move(lifted) and self.move(base)

    def countdown(self) -> bool:
        print("\n*** RESET THE BLOCKS ***", flush=True)
        for left in range(int(np.ceil(self.cfg.reset_s)), 0, -1):
            if "quit" in self.keys.take():
                return False
            print(f"    next run in {left} s", flush=True)
            time.sleep(min(1.0, self.cfg.reset_s))
        return "quit" not in self.keys.take()

    def loop(self, max_runs: int | None = None) -> None:
        results, n = [], 0
        seed0 = int(time.time()) % 1_000_000
        print(f"{self.info['model']} | mode {self.cfg.mode} | {self.info['phase']}")
        print("enter = success, delete or backspace = fail, tab = pause/resume, space = correct, esc = quit")
        if not self.go_to_base():
            return
        while max_runs is None or n < max_runs:
            print(f"\n=== run {n + 1} ===", flush=True)
            ep = self.episode(seed0 + n)
            if ep is None:
                break
            n += 1
            helped = len(ep["human"]) > 0 and bool(ep["human"].any())
            results.append(ep["success"] and not helped)
            print(f"  {'SUCCESS' if ep['success'] else 'FAIL'} in {ep['seconds']:.1f} s{' (with your help)' if helped else ''}"
                  f" | this session {sum(results)}/{n} without help")
            learning = self.learn_pool.submit(self.learn, ep) if self.cfg.mode == "train" and len(ep["sent"]) else None
            go_on = self.go_to_base() and self.countdown()
            if learning is not None:
                if not learning.done():
                    print("    still learning ...", flush=True)
                s = learning.result()
                edit = f", average edit {s['mean_edit_deg']:.2f} deg" if "mean_edit_deg" in s else ""
                print(f"    [{s['phase']}] episode {s['episodes']}, {s['samples']} samples, learned in {s['learn_s']:.1f} s{edit}"
                      f" | last {s['last20']}: {s['last20_success_without_help']} successes without help")
            if not go_on:
                break

    def close(self) -> None:
        for pool in (self.pool, self.ask_pool, self.learn_pool):
            pool.shutdown(wait=True)


@parser.wrap()
def main(cfg: RunConfig):
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.teleoperators import make_teleoperator_from_config

    client, keys = Client(cfg.server), Keyboard()
    robot = make_robot_from_config(cfg.robot)
    teleop = make_teleoperator_from_config(cfg.teleop) if cfg.teleop else None
    runner = None
    try:
        runner_info = list(robot.action_features)
        client.ask("hello", timeout=10.0, joint_names=runner_info)  # check the server before the arms get power
        robot.connect()
        if teleop is not None:
            teleop.connect()
        runner = Runner(cfg, robot, Takeover(teleop, runner_info, cfg.handover_s), keys, client)
        keys.start()
        runner.loop()
    finally:
        keys.stop()
        if runner is not None:
            runner.takeover.release()
            runner.close()
        for device in (teleop, robot):
            if device is not None and device.is_connected:
                device.disconnect()
        client.close()


if __name__ == "__main__":
    main()
