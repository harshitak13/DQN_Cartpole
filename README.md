# DQN CartPole — From Scratch in C++

A Deep Q-Network (DQN) implementation in pure C++ with no external ML libraries. Trains an agent to balance a pole on a cart, replicating the classic [CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/) environment.

---

## What's Inside

| File | Description |
|---|---|
| `main.cpp` | DQN training loop — epsilon-greedy, Bellman targets, target network sync |
| `neural_net.h` | Fully-connected neural net with He init, ReLU activations, backprop, SGD |
| `cartpole.h` | CartPole physics simulation (matches OpenAI Gym v1 exactly) |
| `replay_buffer.h` | Fixed-capacity experience replay buffer with random sampling |
| `Makefile` | Build config (Linux/macOS) |

---

## How DQN Works

```
Agent observes state s
       ↓
Online network → Q(s, a) for all actions
       ↓
Pick action via ε-greedy (explore vs exploit)
       ↓
Environment returns (s', r, done)
       ↓
Store (s, a, r, s', done) in Replay Buffer
       ↓
Sample random mini-batch from buffer
       ↓
Compute target: r + γ * max Q_target(s', a')
       ↓
Minimize MSE loss, update Online Network
       ↓
Every N episodes: sync Target Network ← Online Network
```

---

## Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| Hidden layers | 128 × 128 | Network architecture |
| Learning rate | 0.001 | SGD step size |
| Gamma (γ) | 0.99 | Discount factor |
| Epsilon start | 1.0 | Initial exploration rate |
| Epsilon end | 0.01 | Minimum exploration rate |
| Epsilon decay | 0.995 | Per-episode decay |
| Batch size | 64 | Transitions per training step |
| Buffer size | 10,000 | Replay memory capacity |
| Target update | 10 episodes | How often to sync target network |
| Warmup steps | 500 | Steps before training starts |

---

## Build & Run

### Windows (WSL — Recommended)

Open PowerShell and launch WSL:

```powershell
wsl
```

Then inside the WSL terminal:

```bash
cd /mnt/c/Users/harsh/Desktop/ADIA\ LAB/Projects/cartpole
sudo apt install g++ -y
g++ -std=c++17 -O2 -o dqn_cartpole main.cpp
./dqn_cartpole
```

### Linux / macOS

```bash
make
./dqn_cartpole
```

Or without make:

```bash
g++ -std=c++17 -O2 -o dqn_cartpole main.cpp
./dqn_cartpole
```

---

## Expected Output

```
Episode | Score | Epsilon | Avg(last 10)
--------|-------|---------|-------------
     10 |  21.0 |     1.0 |         19.8
     ...
    220 |  73.0 |     0.3 |         43.5
    230 | 160.0 |     0.3 |         86.7
    240 | 236.0 |     0.3 |        194.9
    ...
✓ Solved at episode XXX (avg score = 475+)
```

The agent starts with random behaviour (~10–20 score), then learns rapidly around episode 200–250 as epsilon decays and the replay buffer fills with useful transitions.

---

## Possible Improvements

- **Adam optimizer** — replaces SGD, much more stable training
- **Bigger network** — try 256 × 256 hidden units
- **Double DQN** — reduces Q-value overestimation
- **Prioritized replay** — sample important transitions more often
- **Dueling DQN** — separate value and advantage streams

---

## Requirements

- C++17 or later
- `g++` (GCC) or `clang++`
- No external libraries required
