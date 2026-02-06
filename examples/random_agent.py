#!/usr/bin/env python3
"""Run a random agent in the Aether Arena environment.

This script demonstrates basic environment interaction with
random actions and prints episode statistics.

Usage:
    python examples/random_agent.py
    python examples/random_agent.py --episodes 10 --render
"""

import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Run random agent in Aether Arena")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes")
    parser.add_argument("--max-steps", type=int, default=500, help="Max steps per episode")
    parser.add_argument("--render", action="store_true", help="Render the environment")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    from aether.envs import ArenaEnv

    # Set random seed
    np.random.seed(args.seed)

    # Create environment
    render_mode = "human" if args.render else None
    env = ArenaEnv(
        render_mode=render_mode,
        num_agents=1,
        num_boxes=2,
        max_episode_steps=args.max_steps,
    )

    print("Aether Arena - Random Agent Demo")
    print("=" * 40)
    print(f"Action space: {env.action_space}")
    print(f"Observation space: {env.observation_space}")
    print()

    episode_rewards = []
    episode_lengths = []

    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        episode_reward = 0
        step = 0

        while True:
            # Random action
            action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step += 1

            if args.render:
                env.render()

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        episode_lengths.append(step)

        print(f"Episode {ep + 1}: reward={episode_reward:.2f}, steps={step}")

    env.close()

    print()
    print("Summary")
    print("-" * 40)
    print(f"Mean reward: {np.mean(episode_rewards):.2f} +/- {np.std(episode_rewards):.2f}")
    print(f"Mean length: {np.mean(episode_lengths):.1f} +/- {np.std(episode_lengths):.1f}")


if __name__ == "__main__":
    main()
