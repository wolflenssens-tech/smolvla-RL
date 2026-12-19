# Guide

Run every command from the repository root. The [README](../README.md) explains how RLT works.

## Before you start

| File | Change |
|---|---|
| [`rlt-server.yaml`](../configs/server/rlt-server.yaml) | `model`, `task` and `token.dataset`: your SmolVLA model, its task text and the dataset it was trained on |
| [`SO-101.rlt.yaml`](../configs/robot/SO-101.rlt.yaml) | Ports, camera numbers and `base_position` |

The example model and dataset are public, so you can train the token without changing the server file. Calibrate the arms as in
[the tutorial](https://github.com/wolflenssens-tech/Bimanual-imitation-Learning/blob/main/docs/01-setup.md#calibrate). Private models need `hf auth login` on the server.

Keep a hand near the power switch on the first run.

## Once: train the RL token (GPU server)

```
python rlt/rlt_train_token.py --config_path=configs/server/rlt-server.yaml
```

This needs about 5 GB of RAM for the example dataset. At the end the script checks the token on demonstrations it was not trained on.
Train a new token whenever you change the SmolVLA model. The server does not start with a token from another model.

## Run and learn

Open an SSH tunnel from the laptop, because the server only listens on its own localhost:

```
ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:7447:127.0.0.1:7447 <user>@<gpu-server>
```

In that session, inside the cloned repository:

```
python rlt/rlt_server.py --config_path=configs/server/rlt-server.yaml
```

In a second terminal on the laptop:

```
python rlt/rlt_run.py --config_path=configs/robot/SO-101.rlt.yaml
```

| Key | Action |
|---|---|
| Enter | Success, ends the run |
| Delete or Backspace | Fail, ends the run |
| Tab | Pause or resume. On pause, the leaders move to match the followers |
| Space | Start or stop a correction while paused |
| Esc or Q | Quit. The current run is not used |

Do not press Enter to pause. It ends the run as a success, and the head learns from that.

For a correction, press Tab, then Space. Move the arms. Press Space and Tab again to hand back control.

### When to correct

You can do without corrections, but they can speed up the learning. In runs 1 to 10, only judge. From run 11, correct in about 1 in 3 runs,
at most once per run and only when the robot is clearly about to fail. Let the robot finish after a correction. Then press Enter if the
blocks are stacked or Delete if not.

### During and after a run

The keys work in every window, so do not type elsewhere during a run. No key within 45 s counts as a fail.

After each run, and once before the first, the arms open the grippers, lift and drive back to `base_position`. Keep your hands away until the
countdown starts. Esc stops the move. Then you get 6 seconds to reset the blocks while the server learns. If it needs longer, the arms wait.

`base_position` in the laptop yaml is the median start pose of the example demonstrations. Change it for another robot or dataset.

| Runs | What happens |
|---|---|
| First 10 | Plain SmolVLA, only collects data |
| Until 3 successes and 1 fail | SmolVLA plus small random changes |
| After that | The head learns after every run |

Add `--mode=base` for plain SmolVLA or `--mode=eval` for the learned head. Neither learns. To see if the head helps, do the same
number of runs with both and compare the success rates.

Everything is saved in `output_dir` after each run. Start the server again with the same folder to continue, or a new folder to start over.

## Settings worth tuning

| Setting (server yaml) | Effect |
|---|---|
| `overlap` | Raise it if the arms often wait for the server. Use a new `output_dir` after changing it |
| `noise_deg` | Lower it if the arms shake |
| `beta` | Raise it if the robot gets worse than plain SmolVLA |
| `frame_stride` | 5 or 10 shortens the learning pause, but each run teaches less |

## Tests

No robot needed: `python rlt/test_rlt.py`
