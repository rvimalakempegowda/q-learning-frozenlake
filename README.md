# Q‑Learning on FrozenLake

This project implements a classic Q‑learning agent to solve the
`FrozenLake‑v1` environment from the OpenAI Gym suite. FrozenLake is a
grid‑world task where an agent must navigate a frozen surface to reach a goal
while avoiding holes.  The environment is **stochastic**, meaning movement
actions may slip to adjacent tiles, making the problem suitable for
reinforcement‑learning algorithms.

## Overview

- **Environment:**  [`FrozenLake‑v1`](https://gymnasium.farama.org/environments/toy_text/frozen_lake/)
  from the Gymnasium library, configured with a `4x4` grid and slippery
  dynamics.
- **Algorithm:**  Tabular Q‑learning with epsilon‑greedy exploration.
- **Outputs:**  The training script prints the average reward per 100
  episodes and saves the learned Q‑table as a NumPy binary file.
- **Usage:**  Run the training script from the command line to train and
  evaluate the agent.

## Requirements

- Python 3.10+
- gymnasium (or gym)
- numpy

Install dependencies with:

```
pip install -r requirements.txt
```

## Running the project

Train the Q‑learning agent for a specified number of episodes (default 10 000):

```
python q_learning_frozenlake.py --episodes 10000
```

After training, the script will report the average reward over the last
100 episodes.  You can inspect the saved `q_table.npy` file or modify the
script to watch the agent interact with the environment.

This simple example serves as a foundation for experimenting with other
reinforcement‑learning algorithms and environments.
