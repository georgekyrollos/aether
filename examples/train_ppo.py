#!/usr/bin/env python3
"""Train a PPO agent on the Aether Arena environment.

This script demonstrates training with Stable-Baselines3's PPO algorithm.
Requires the [train] optional dependencies:
    pip install -e ".[train]"

Usage:
    python examples/train_ppo.py
    python examples/train_ppo.py --timesteps 50000 --eval
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Train PPO on Aether Arena")
    parser.add_argument("--timesteps", type=int, default=10000, help="Training timesteps")
    parser.add_argument("--eval", action="store_true", help="Evaluate after training")
    parser.add_argument("--eval-episodes", type=int, default=5, help="Evaluation episodes")
    parser.add_argument("--save-model", type=str, default=None, help="Path to save model")
    parser.add_argument("--record", action="store_true", help="Record evaluation video")
    args = parser.parse_args()

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.evaluation import evaluate_policy
    except ImportError:
        print("Error: stable-baselines3 is required for training.")
        print("Install with: pip install -e '.[train]'")
        return

    from aether.envs import ArenaEnv

    print("Aether Arena - PPO Training")
    print("=" * 40)

    # Create vectorized environment
    def make_env():
        return ArenaEnv(
            render_mode=None,
            num_agents=1,
            num_boxes=2,
            max_episode_steps=500,
        )

    env = make_vec_env(make_env, n_envs=4)

    print(f"Training for {args.timesteps} timesteps...")
    print()

    # Create PPO agent
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
    )

    # Train
    model.learn(total_timesteps=args.timesteps)

    print()
    print("Training complete!")

    # Save model if requested
    if args.save_model:
        model.save(args.save_model)
        print(f"Model saved to: {args.save_model}")

    # Evaluate if requested
    if args.eval:
        print()
        print("Evaluating trained agent...")

        eval_env = ArenaEnv(
            render_mode="human" if not args.record else "rgb_array",
            num_agents=1,
            num_boxes=2,
        )

        mean_reward, std_reward = evaluate_policy(
            model,
            eval_env,
            n_eval_episodes=args.eval_episodes,
            render=True,
        )

        print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")

        eval_env.close()

    # Record video if requested
    if args.record:
        print()
        print("Recording evaluation video...")

        from aether.utils.recording import record_episode

        record_env = ArenaEnv(render_mode="rgb_array", num_agents=1, num_boxes=2)

        def policy(obs):
            action, _ = model.predict(obs, deterministic=True)
            return action

        video_path = record_episode(
            record_env,
            policy=policy,
            output_path="ppo_evaluation.mp4",
            max_steps=500,
        )

        print(f"Video saved to: {video_path}")
        record_env.close()

    env.close()


if __name__ == "__main__":
    main()
