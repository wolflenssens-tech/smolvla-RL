# SmolVLA + RLT

A SmolVLA model, trained to stack blocks with two SO-101 arms, does not always succeed. Here is a run that failed:

<p align="center">
  <img src="docs/images/failed-run.webp" alt="Two robot arms try to stack two white blocks. The top block drops off. Wolf, sitting behind the arms, reaches for the laptop and then puts the blocks back" width="440">
  <br>
  <sub>SmolVLA controls the arms by itself, shown at double speed. The second block drops off. Both blocks are put back for the next try.</sub>
</p>

With RLT (RL Token), the robot learns from runs like this. A small network on top of SmolVLA, the RL head, adjusts its movements a little. It learns from the success or fail you press after every run.

The method is from the paper [RL Token: Bootstrapping Online RL with Vision-Language-Action Models](https://arxiv.org/abs/2604.23073). This is an unofficial implementation for two arms, built on [LeRobot](https://github.com/huggingface/lerobot) 0.7.0.

It is experimental. RLT runs on the robot. Its success rate has not been compared with plain SmolVLA yet.

## How it works

<img src="docs/images/rlt-actor-critic.svg" alt="During a run, the actor adjusts SmolVLA's action chunk and the robot runs it. After the run you press success or fail, the critic learns what leads to a success and trains the actor for the next run" width="100%">

SmolVLA is frozen, so its weights never change. It looks at the cameras and the joint positions and predicts an action chunk: the joint targets for the next 10 steps (0.33 s). A small transformer encoder packs what SmolVLA sees into one vector, the RL token. You train that encoder once on your demonstrations.

The RL head on top of it has an actor and a critic. The actor gets the token, the joint positions and the action chunk. It changes each joint target by at most 5 degrees. At the start that change is zero, so the robot begins as plain SmolVLA.

### What the head learns

The critic predicts how likely a change is to end in a success. After every run it learns from all runs so far. Then it trains the actor, so the next attempt builds on the earlier ones.

<img src="docs/images/critic-actor.svg" alt="Example: the robot tries grasping higher, as planned and lower. You judge the runs, the critic rates lower grasps best, and the actor starts to grasp lower on purpose" width="100%">

The robot adds small random variations to its movements (exploration). Say the runs with a slightly lower gripper succeed more often. The critic then gives a higher value to "slightly lower" in that situation. The actor is trained to pick what the critic rates highest, so it starts to go lower on purpose. (The scores in the picture are made up.)

A penalty keeps the actor close to SmolVLA. There are two critics and the lowest of the two counts, so the head does not get too optimistic. This way of training is called TD3.

### One run

<img src="docs/images/failed-run-frames.jpg" alt="Five frames from the video: the arms run, the blocks are almost stacked, the top block drops off, a key press on the laptop, and the blocks go back" width="100%">

You press Enter for a success or Delete for a fail. That is the only reward: 1 for a success and 0 for a fail. The arms drive back to their start position. Then you have 6 seconds to put the blocks back while the head learns on the GPU server.

The first 10 runs are plain SmolVLA and only collect data. The head also needs at least 3 successes and 1 fail before it starts to change anything.

If a run is going wrong, you can take over with the leader arms. The actor then learns to move towards your correction.

## The data

<img src="docs/images/demonstration.jpg" alt="Six moments from one demonstration, seen by the top, left wrist and right wrist cameras" width="100%">

This is one demonstration as the model sees it. The [dataset](https://huggingface.co/datasets/wolfL/bimanual_block_stacking_v5) has 122 episodes, 31 minutes in total, recorded at 30 fps with three cameras. The SmolVLA model trained on it is [public](https://huggingface.co/wolfL/bimanual_smolvla_v3) as well.

<p align="center">
  <img src="docs/images/block-positions.jpg" alt="The first top camera frames of 106 episodes laid over each other. The blocks form a white patch on the left and one on the right" width="75%">
  <br>
  <sub>The first frames of episodes 0 to 105 on top of each other. The white patches are all the places where a block started.</sub>
</p>

The demonstrations were recorded in batches of 10 from the same spot. After each batch, the blocks were moved a little. The pink tape marks the spot. If you spread the data too thin, the robot misses the block.

## Run it yourself

| Leader arms, for corrections | Follower arms, with a camera on each wrist |
|---|---|
| <img src="docs/images/leader-arms.jpg" alt="A grey and a red SO-101 leader arm on a table"> | <img src="docs/images/follower-arms.jpg" alt="The two follower arms above a gridded cutting mat with one white block"> |

You need four SO-101 arms, three cameras, a GPU server you can reach over SSH and a SmolVLA model trained on your task. The [bimanual imitation learning tutorial](https://github.com/wolflenssens-tech/Bimanual-imitation-Learning) explains how to build the setup, record data and train the model.

Install this on the laptop and on the server:

```
git clone https://github.com/wolflenssens-tech/smolvla-RL.git
cd smolvla-RL
pip install "lerobot[core-scripts,feetech,training,remote,smolvla]==0.7.0"
```

Then follow the [guide](docs/guide.md). It comes down to three commands:

| Where | Command |
|---|---|
| Server, once | `python rlt/rlt_train_token.py --config_path=configs/server/rlt-server.yaml` |
| Server | `python rlt/rlt_server.py --config_path=configs/server/rlt-server.yaml` |
| Laptop | `python rlt/rlt_run.py --config_path=configs/robot/SO-101.rlt.yaml` |

Without a robot you can run `python rlt/test_rlt.py`. It goes through the whole loop with a fake one.

## Differences from the paper

| | Paper | Here |
|---|---|---|
| Output of the head | The whole move | A change of at most 5 degrees per joint |
| What it practises | The hardest part of the task | The whole task |
| Human correction | Replaces the reference move in training | Is the target for the change |

Training on the whole task is simpler to run but learns more slowly.

## Code

`rlt_agent.py` has the actor, the two critics and the learning step (TD3). `rlt_vla.py` has the frozen SmolVLA and the token encoder. `rlt_server.py` runs on the GPU and `rlt_run.py` controls the robot from the laptop. All of it is in [`rlt/`](rlt).

## Credits

RL Token is by Charles Xu, Jost Tobias Springenberg, Michael Equi, Ali Amin, Adnan Esmail, Sergey Levine and Liyiming Ke. [Reytuag/lerobot](https://github.com/Reytuag/lerobot) was used as a reference. No code was copied from it.

Made by [Wolf Lenssens](https://github.com/wolflenssens-tech). [Apache-2.0](LICENSE).
