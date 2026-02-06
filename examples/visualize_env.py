#!/usr/bin/env python3
"""Visualize the Aether Arena environment interactively.

This script launches the Arena environment with a human viewer,
allowing you to see the Aether visual style and watch random agents
interact with the environment.

Usage:
    python examples/visualize_env.py
    python examples/visualize_env.py --agents 2 --boxes 3
"""

import argparse
import time


def main():
    parser = argparse.ArgumentParser(description="Visualize Aether Arena environment")
    parser.add_argument("--agents", type=int, default=1, help="Number of agents (1-4)")
    parser.add_argument("--boxes", type=int, default=2, help="Number of movable boxes")
    parser.add_argument("--size", type=float, default=8.0, help="Arena size")
    parser.add_argument("--steps", type=int, default=2000, help="Number of steps to run")
    parser.add_argument("--no-walls", action="store_true", help="Disable boundary walls")
    args = parser.parse_args()

    from aether.envs import ArenaEnv

    print("Creating Aether Arena environment...")
    print(f"  - Agents: {args.agents}")
    print(f"  - Boxes: {args.boxes}")
    print(f"  - Arena size: {args.size}")
    print()

    env = ArenaEnv(
        render_mode="human",
        num_agents=args.agents,
        num_boxes=args.boxes,
        arena_size=args.size,
        with_walls=not args.no_walls,
    )

    print("Launching viewer... (close window to exit)")
    print()
    print("Visual style checklist:")
    print("  [ ] Colors are vibrant and flat (coral, teal, gold)")
    print("  [ ] Lighting is soft with minimal harsh shadows")
    print("  [ ] Floor is light gray/white (cloud color)")
    print("  [ ] Shapes are clean geometric primitives")
    print()

    obs, info = env.reset()

    try:
        for step in range(args.steps):
            # Random actions
            action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            env.render()

            if terminated or truncated:
                obs, info = env.reset()

            # Small delay for visualization
            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        env.close()
        print("Done!")


if __name__ == "__main__":
    main()
