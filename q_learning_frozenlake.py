"""
q_learning_frozenlake.py
========================

Train a tabular Q‑learning agent on the FrozenLake environment.  FrozenLake is a
simple grid‑world problem where the agent must reach a goal without falling
into holes.  Movements are stochastic (slippery), so learning an optimal policy
requires balancing exploration and exploitation.

The script allows customisation of the number of training episodes and the
learning hyperparameters.  After training, it saves the learned Q‑table to
`q_table.npy` and prints the average reward over the final 100 episodes.

Example usage:

    python q_learning_frozenlake.py --episodes 5000 --alpha 0.8 --gamma 0.95 --epsilon 0.1

"""

import argparse
import numpy as np

try:
    import gymnasium as gym
except ImportError:
    import gym  # fallback for older gym versions


def train_q_learning(
    env_name: str = "FrozenLake-v1",
    episodes: int = 10000,
    alpha: float = 0.8,
    gamma: float = 0.95,
    epsilon: float = 0.1,
    epsilon_decay: float = 0.999,
) -> np.ndarray:
    """Train a Q‑learning agent and return the learned Q‑table."""
    env = gym.make(env_name, is_slippery=True)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    q_table = np.zeros((n_states, n_actions))

    def choose_action(state: int, eps: float) -> int:
        if np.random.rand() < eps:
            return env.action_space.sample()
        return int(np.argmax(q_table[state]))

    rewards: list[float] = []
    for episode in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        while not done:
            action = choose_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            best_next_action = np.argmax(q_table[next_state])
            td_target = reward + gamma * q_table[next_state][best_next_action]
            td_error = td_target - q_table[state][action]
            q_table[state][action] += alpha * td_error
            state = next_state
            total_reward += reward
        epsilon *= epsilon_decay  # decay exploration rate
        rewards.append(total_reward)
        # Print progress occasionally
        if (episode + 1) % 1000 == 0:
            avg_reward = np.mean(rewards[-100:])
            print(f"Episode {episode + 1}/{episodes}: average reward (last 100 eps) = {avg_reward:.2f}")
    return q_table


def main():
    parser = argparse.ArgumentParser(description="Train a Q‑learning agent on FrozenLake.")
    parser.add_argument("--episodes", type=int, default=10000, help="Number of training episodes")
    parser.add_argument("--alpha", type=float, default=0.8, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.95, help="Discount factor")
    parser.add_argument("--epsilon", type=float, default=0.1, help="Initial exploration rate")
    parser.add_argument("--epsilon-decay", type=float, default=0.999, help="Exploration decay per episode")
    args = parser.parse_args()

    q_table = train_q_learning(
        episodes=args.episodes,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=args.epsilon,
        epsilon_decay=args.epsilon_decay,
    )
    np.save("q_table.npy", q_table)
    print("Training complete. Q‑table saved to q_table.npy.")


if __name__ == "__main__":
    main()
