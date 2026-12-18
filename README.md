<img src="docs/images/banner.svg" alt="SmolVLA plus RLT: a robot policy that learns after every run" width="100%">

<p align="center">
  <a href="https://arxiv.org/abs/2604.23073"><img src="https://img.shields.io/badge/Paper-RL_Token-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="RL Token paper on arXiv"></a>
  <a href="https://huggingface.co/models?author=wolfL&sort=created"><img src="https://img.shields.io/badge/Models-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Models on Hugging Face"></a>
  <a href="https://github.com/wolflenssens-tech/Bi-manual-RL"><img src="https://img.shields.io/badge/Robot_setup-Bi--manual--RL-4ea1ff?style=for-the-badge&logo=github&logoColor=white" alt="The robot setup: Bi-manual-RL"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-3fb950?style=for-the-badge" alt="Apache 2.0 license"></a>
</p>

A model trained on demonstrations gets a task mostly right, then keeps making the same mistakes. RLT lets it practise. A small network sits on top of the model, gets a success or a fail after every run, and learns from it.

This is an unofficial implementation of [RL Token](https://arxiv.org/abs/2604.23073) for [SmolVLA](https://huggingface.co/docs/lerobot/smolvla) and two SO-101 arms, built on [LeRobot](https://github.com/huggingface/lerobot) 0.7.0.

<p align="center">
  <img src="docs/images/stacking.gif" alt="Two robot arms stack one block on another, seen from the left wrist, top and right wrist cameras" width="100%">
  <br>
  <sub>The task, shown by a human demonstration at double speed: place a block, then stack another on top.</sub>
</p>

## How it works

<img src="docs/images/how-it-works.svg" alt="SmolVLA turns camera images and joint positions into an RL token and a planned move. The RL head combines both and changes the move by up to 5 degrees before the robot runs it" width="100%">

1. SmolVLA looks at the cameras and plans the next move. Its weights never change.
2. A small encoder packs what SmolVLA sees into one vector, the **RL token**. You train it once, on your demonstrations.
3. The **RL head** reads the token, the joints and the planned move. It answers with a small change to that move.

The head is tiny compared to SmolVLA, so it can learn in the pause between two runs.

### It starts as SmolVLA and stays close

<img src="docs/images/edit-limit.svg" alt="Illustration: the RL head moves a joint target away from SmolVLA's plan but always stays within 5 degrees of it" width="100%">

Before any learning, the change is zero. After that, the head can move a joint target by at most 5 degrees. It cannot invent a completely different movement. The graph is an illustration, not a recording.

### It learns from one key press

<img src="docs/images/run-cycle.svg" alt="One cycle: the robot runs, you judge it, the arms drive back, and the head learns while you reset the blocks" width="100%">

Enter means success. Delete means fail. There is no reward model to train.

Behind the RL head are two roles. The **critic** learns which moves lead to success. The **actor** makes the change to SmolVLA's move.

<img src="docs/images/critic-actor.svg" alt="Example: the robot tries grasping higher, as planned and lower. You judge the runs, the critic rates lower grasps best, and the actor starts to grasp lower on purpose" width="100%">

The robot tries small random variations and you judge each run. Say that runs with a slightly lower gripper succeed more often. The critic starts to rate "slightly lower" higher in that situation. The actor shifts a little that way, until it does so on purpose and no longer needs the randomness. The numbers in this picture are made up to show the idea.

A success only comes at the end, but the moves before it deserve credit too. Moves close to the success count the most:

<img src="docs/images/reward.svg" alt="The value of a step in a 15 second successful run rises from 0.41 at the start to 1.00 at the end" width="100%">

You can also take over with the leader arms during a run. The actor learns to move towards your correction. This is optional, but it can speed up the learning.

### It needs some runs first

<img src="docs/images/phases.svg" alt="Runs 1 to 10 are plain SmolVLA. Then small random changes until there are 3 successes and 1 fail. After that the head learns after every run" width="100%">

## Try it

You need two SO-101 follower arms, two leader arms, three cameras, a GPU server you can reach over SSH, and a SmolVLA model trained on your task. [Bi-manual-RL](https://github.com/wolflenssens-tech/Bi-manual-RL) explains how to build the setup, record data and train that model.

```
git clone https://github.com/wolflenssens-tech/smolvla-RLT.git
cd smolvla-RLT
pip install "lerobot[core-scripts,feetech,training,remote,smolvla]==0.7.0"
```

| Where | Command |
|---|---|
| Server, once | `python rlt/rlt_train_token.py --config_path=configs/server/rlt-server.yaml` |
| Server | `python rlt/rlt_server.py --config_path=configs/server/rlt-server.yaml` |
| Laptop | `python rlt/rlt_run.py --config_path=configs/robot/SO-101.rlt.yaml` |

Change the model, ports and cameras first. The **[guide](docs/guide.md)** has every step, the keys and the settings.

No robot? The tests run the whole loop with a fake one: `python rlt/test_rlt.py`

## Status

Experimental. We have started running it on our two arms. We have not measured yet if the learned head beats plain SmolVLA, so there are no success rates here. The guide explains how to compare the two.

## What differs from the paper

| | Paper | Here |
|---|---|---|
| Output of the head | The whole move | A change of at most 5 degrees per joint |
| What it practises | The hardest part of the task | The whole task, from start to end |
| Human correction | Replaces the reference move in training | Is the target for the change |

Training on the whole task is simpler to run, but it learns more slowly.

## What is in here

| File | Contents |
|---|---|
| `rlt/rlt_server.py` | Runs SmolVLA and the head on the GPU, learns after each run |
| `rlt/rlt_run.py` | Robot loop on the laptop |
| `rlt/rlt_agent.py` | The actor, two critics and the learning step (TD3) |
| `rlt/rlt_vla.py` | Frozen SmolVLA and the RL token encoder |
| `rlt/rlt_train_token.py` | Trains the RL token |
| `rlt/rlt_takeover.py` | Keys and leader arm takeover |
| `rlt/rlt_link.py` | Connection between laptop and server |

## Credits

The method is from *RL Token: Bootstrapping Online RL with Vision-Language-Action Models* by Charles Xu, Jost Tobias Springenberg, Michael Equi, Ali Amin, Adnan Esmail, Sergey Levine and Liyiming Ke ([arXiv 2604.23073](https://arxiv.org/abs/2604.23073)). We also read [Reytuag/lerobot](https://github.com/Reytuag/lerobot) for reference. No code was copied from it.

Made by [Wolf Lenssens](https://github.com/wolflenssens-tech). Licensed under [Apache-2.0](LICENSE).
