"""Tests without robot or GPU:  python rlt/test_rlt.py [part of a test name ...]"""
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch
from rlt_agent import Agent, RLConfig
from rlt_link import Client, pack, serve, unpack
from rlt_run import RunConfig, Runner
from rlt_server import RLTServer
from rlt_takeover import Keyboard, Takeover, key_name
from rlt_vla import ServerConfig, TokenAutoencoder, TokenConfig

JOINTS = [f"{s}_{j}.pos" for s in ("left", "right") for j in ("pan", "grip")]
CAMS = ["left_wrist", "top", "right_wrist"]
J = len(JOINTS)


def agent(**kw) -> Agent:
    torch.manual_seed(0)
    cfg = RLConfig(**{"warmup_episodes": 0, "min_successes": 1, "hidden": 64, **kw})
    return Agent(cfg, 8, torch.zeros(J), torch.ones(J), torch.full((J,), 5.0))


def recording(T=60, segment=None, human=None, success=True, stride=2, C=10) -> dict:
    """sent[t] = t everywhere, so the numbers in a sample show which steps it covers."""
    steps = torch.arange(T).float()[:, None].expand(T, J).clone()
    frames = torch.arange(0, T, stride)
    return {"joints": torch.zeros(T, J), "sent": steps, "success": success,
            "segment": torch.zeros(T).long() if segment is None else segment,
            "human": torch.zeros(T).bool() if human is None else human,
            "frames": frames, "z": torch.randn(len(frames), 8), "ref": torch.zeros(len(frames), C, J)}


def test_samples_cover_the_right_steps():
    a = agent()
    s = a.make_samples(recording(60))
    assert torch.allclose(s["action"][0, :, 0] * 5, torch.arange(6, 16).float())  # frame 0 -> steps 6..15
    assert torch.allclose(s["x"][0, 8 + J:].view(6, J)[:, 0] * 5, torch.arange(0, 6).float())  # committed steps 0..5
    assert torch.allclose(s["next_x"][0, 8 + J:].view(6, J)[:, 0] * 5, torch.arange(10, 16).float())
    end = s["cont"] == 0
    assert end.any() and (s["reward"][end] > 0).all() and (s["reward"][~end] == 0).all()
    assert abs(float(s["reward"][-1]) - 0.998 ** (59 - 52)) < 1e-5  # last usable frame is 52
    assert (a.make_samples(recording(60, success=False))["reward"] == 0).all()


def test_samples_never_cross_a_takeover():
    seg = torch.cat([torch.zeros(30), torch.ones(30)]).long()
    human = seg.bool()
    a = agent()
    s = a.make_samples(recording(60, seg, human))
    first, last = s["action"][:, 0, 0] * 5, s["action"][:, -1, 0] * 5
    assert ((first >= 30) == (last >= 30)).all()
    by_human = first >= 30
    assert (s["target_edit"][by_human] == 5).all()  # far from SmolVLA: limited to max_edit_deg
    assert (s["target_edit"][~by_human] == 0).all()


def test_starts_exactly_as_smolvla_and_edit_is_limited():
    a = agent(noise_deg=0.0)
    z, q, pend, ref = torch.randn(1, 8), torch.randn(1, J), torch.randn(1, 6, J), torch.randn(1, 10, J) * 30
    assert torch.allclose(a.act(z, q, pend, ref, explore=False), ref[0], atol=1e-4)
    with torch.no_grad():
        a.actor[-1].bias += 100
    assert abs(float((a.act(z, q, pend, ref, False) - ref[0]).max()) - 5.0) < 1e-3
    b = agent(warmup_episodes=5)
    assert torch.equal(b.act(z, q, pend, ref, explore=True), ref[0])  # warmup: no noise either


def test_actor_waits_for_successes():
    a = agent(min_successes=2)
    for win in (False, False, True):
        a.add_episode(a.make_samples(recording(60, success=win)), win, False)
    a.learn(20)
    assert not a.actor_can_learn and float(a.actor[-1].weight.abs().sum()) == 0
    a.add_episode(a.make_samples(recording(60)), True, False)
    a.learn(20)
    assert a.actor_can_learn and float(a.actor[-1].weight.abs().sum()) > 0


def test_learns_from_success_and_fail_only():
    """Toy robot: a run succeeds only if joint 0 ends up more than 1.5 deg above SmolVLA. SmolVLA itself never does."""
    a = agent(noise_deg=2.0, beta=0.1, min_successes=3, lr=1e-3)
    z, q, pend, ref = torch.zeros(1, 8), torch.zeros(1, J), torch.zeros(1, 6, J), torch.zeros(1, 10, J)

    def run(explore):
        T = 16
        sent = torch.zeros(T, J)
        sent[6:] = a.act(z, q, pend, ref, explore)
        win = bool(sent[6:, 0].mean() > 1.5)
        ep = recording(T, success=win) | {"sent": sent}
        ep["z"] = torch.zeros(len(ep["frames"]), 8)
        return ep, win

    assert not run(False)[1]
    for _ in range(150):
        ep, win = run(True)
        a.add_episode(a.make_samples(ep), win, False)
        a.learn(20)
    assert run(False)[1], "the head did not learn the toy task"


def test_save_and_continue():
    with tempfile.TemporaryDirectory() as d:
        a = agent()
        for win in (True, False):
            s = a.make_samples(recording(60, success=win))
            a.add_episode(s, win, False)
            a.learn(10)
            a.save(Path(d), s)
        b = agent()
        assert b.load(Path(d)) and b.log == a.log and b.updates == 20
        assert all(torch.equal(p, q) for p, q in zip(a.actor.parameters(), b.actor.parameters(), strict=True))
        assert sum(len(e["reward"]) for e in b.episodes) == sum(len(e["reward"]) for e in a.episodes)


def test_token_autoencoder_learns():
    torch.manual_seed(0)
    m = TokenAutoencoder(16, 6, layers=1, heads=2)
    data = torch.randn(32, 1, 16).expand(-1, 6, -1) + 0.1 * torch.randn(32, 6, 16)
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    first = float(m.loss(data).detach())
    for _ in range(150):
        opt.zero_grad()
        loss = m.loss(data)
        loss.backward()
        opt.step()
    assert float(loss) < first * 0.3 and m.encode(data).shape == (32, 16)


def test_message_round_trip():
    m = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": [b"x"], "c": True}
    out = unpack(pack(m))
    assert np.array_equal(out["a"], m["a"]) and out["b"] == [b"x"] and out["c"] is True


# ---- the complete loop: real network link and server, fake SmolVLA, robot and leader arms --------------------------
class FakeVLA:
    horizon, n_joints = 50, J
    image_keys = [f"observation.images.{c}" for c in CAMS]

    def __call__(self, images, joints, seed=0):
        assert list(images) == self.image_keys and images[self.image_keys[0]].shape[1:] == (3, 48, 64)
        return torch.randn(len(joints), 6, 16), joints[:, None].float() + torch.arange(50)[None, :, None] * 0.1


class FakeRobot:
    action_features = dict.fromkeys(JOINTS, float)

    def __init__(self):
        self.q, self.sent = np.zeros(J), []

    def get_observation(self):
        img = np.zeros((48, 64, 3), np.uint8)
        return {**dict(zip(JOINTS, self.q, strict=True)), **dict.fromkeys(CAMS, img)}

    def send_action(self, a):
        self.q = np.array([a[j] for j in JOINTS])
        self.sent.append(self.q.copy())
        return a


class FakeTeleop:
    feedback_features = dict.fromkeys(JOINTS, float)

    def __init__(self):
        self.q, self.torque = dict.fromkeys(JOINTS, 0.0), False

    def get_action(self):
        return dict(self.q)

    def send_feedback(self, q):
        self.q = dict(q)

    def enable_torque(self):
        self.torque = True

    def disable_torque(self):
        self.torque = False


def test_full_loop():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as d:
        enc = TokenAutoencoder(16, 6, 1)
        token = {"vla": "fake", "shape": [16, 6, 1], "model": enc.state_dict(), "joint_names": JOINTS,
                 "joint_mean": torch.zeros(J), "joint_std": torch.ones(J), "scale": torch.full((J,), 5.0)}
        cfg = ServerConfig(model="fake", device="cpu", output_dir=d, token=TokenConfig(layers=1),
                           rl=RLConfig(warmup_episodes=1, min_successes=1, max_updates=30))
        server = RLTServer(cfg, FakeVLA(), token)
        stop = threading.Event()
        address = "tcp/127.0.0.1:17447"
        thread = threading.Thread(target=serve, args=(address, server.handle, stop.is_set), daemon=True)
        thread.start()
        time.sleep(0.5)
        client, robot, teleop, keys = Client(address), FakeRobot(), FakeTeleop(), Keyboard()
        run = Runner(RunConfig(robot=None, server=address, reset_s=1, fps=60, max_episode_s=1.5, handover_s=0.1),
                     robot, Takeover(teleop, JOINTS, 0.1), keys, client)

        def at(seconds, *names):
            for i, n in enumerate(names):
                threading.Timer(seconds + 0.3 * i, keys.press, (n,)).start()

        at(1.0, "enter")
        ep = run.episode(1)
        assert ep["success"] and not ep["human"].any() and len(ep["frames"]) == (len(ep["sent"]) + 1) // 2
        assert np.allclose(ep["sent"][:6], 0) and np.abs(np.diff(ep["sent"], axis=0)).max() < 2  # holds, then no jumps
        assert run.learn(ep)["episodes"] == 1

        at(0.6, "tab", "space", "space", "tab", "delete")  # take over, hand back, fail
        ep = run.episode(2)
        assert not ep["success"] and ep["human"].any() and ep["segment"].max() == 4 and not teleop.torque
        s = run.learn(ep)
        assert s["phase"] == "learning" and "mean_edit_deg" in s and s["last20_success_without_help"] == 1

        ep = run.episode(3)  # no key: time limit
        assert not ep["success"] and abs(ep["seconds"] - 1.5) < 0.05
        keys.press("esc")
        run.cfg.mode = "eval"
        assert len(server.agent.log) == 2
        at(0.5, "enter")
        at(2.0, "esc")
        run.loop()  # one eval run, then quit: nothing is learned
        assert len(server.agent.log) == 2
        try:
            client.ask("hello", joint_names=["wrong"])
            raise AssertionError("wrong joint order was accepted")
        except RuntimeError as e:
            assert "joint order" in str(e)
        run.close()
        stop.set()
        thread.join(5)
        client.close()


def test_drives_to_base_position():
    names = [f"{s}_{j}.pos" for s in ("left", "right") for j in ("shoulder_lift", "elbow_flex", "gripper")]

    class Robot(FakeRobot):
        action_features = dict.fromkeys(names, float)

        def __init__(self):
            self.q, self.sent = np.array([20.0, 10, 15, 30, 0, 1]), []

        def get_observation(self):
            return dict(zip(names, self.q, strict=True))

        def send_action(self, a):
            self.q = np.array([a[j] for j in names])
            self.sent.append(self.q.copy())
            return a

    class Server:
        def ask(self, *_, **__):
            return {"chunk": 10, "overlap": 6, "frame_stride": 2, "cameras": []}

    base = [-100.0, 90, 1, -100, 90, 1]
    robot, keys = Robot(), Keyboard()
    run = Runner(RunConfig(robot=None, base_position=base, base_speed=2000, fps=1000), robot, Takeover(None, names), keys, Server())
    start = robot.q.copy()
    assert run.go_to_base()
    path = np.array([start, *robot.sent])
    assert np.allclose(path[-1], base) and np.abs(np.diff(path, axis=0)).max() < 2.1
    lift, elbow, grip = path[:, 0], path[:, 1], path[:, 2]
    assert grip.max() > 39 and np.argmax(grip > 39) <= np.argmax(lift < 19)  # gripper opens before the arm lifts
    assert lift[np.argmax(elbow > 11)] < -5  # lifted before it folds
    assert path[:, 5].max() < 1.5  # a closed, empty gripper stays closed
    n = len(robot.sent)
    assert run.go_to_base() and len(robot.sent) == n  # already there: no movement
    robot.q = start.copy()
    keys.press("esc")
    assert not run.go_to_base() and np.allclose(robot.q, start)
    run.close()


def test_windows_key_codes():
    """The codes Windows sends, through the real listener (no key is pressed)."""
    if sys.platform != "win32":
        return
    k = Keyboard()
    k.start()
    k.stop()
    k.take()
    for code, event in ((0x0D, "success"), (0x2E, "fail"), (0x08, "fail"), (0x6E, "fail"), (0x09, "pause"),
                        (0x20, "correct"), (0x1B, "quit")):
        k.press(key_name(k._listener._event_to_key(0x100, code)))
        assert k.take() == [event], hex(code)
    k.press(None)
    assert k.take() == []


if __name__ == "__main__":
    torch.set_num_threads(1)  # the networks are tiny; more threads only slow them down
    tests = [(n, f) for n, f in list(globals().items())
             if n.startswith("test_") and (len(sys.argv) < 2 or any(w in n for w in sys.argv[1:]))]
    failed = 0
    for name, f in tests:
        t0 = time.perf_counter()
        try:
            f()
            print(f"ok    {name} ({time.perf_counter() - t0:.1f} s)")
        except Exception:
            import traceback
            traceback.print_exc()
            failed += 1
            print(f"FAIL  {name}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.stdout.flush()
    sys.exit(bool(failed))
