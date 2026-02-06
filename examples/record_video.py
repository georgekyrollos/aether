#!/usr/bin/env python3
"""Record a video of the Aether Arena environment."""

from aether.envs import ArenaEnv
import numpy as np

print("Creating environment...")
env = ArenaEnv(
    render_mode="rgb_array",
    num_agents=2,
    num_boxes=3,
    arena_size=5.0,
)

print("Recording frames...")
frames = []
obs, info = env.reset()

for step in range(300):
    # Apply some interesting motion
    action = env.action_space.sample() * 0.8
    obs, reward, terminated, truncated, info = env.step(action)
    frame = env.render()
    if frame is not None:
        frames.append(frame)
    if terminated or truncated:
        obs, info = env.reset()

print(f"Captured {len(frames)} frames at {frames[0].shape}")

# Save as GIF
from PIL import Image
imgs = [Image.fromarray(f) for f in frames[::2]]  # Every other frame for smaller file
imgs[0].save("aether_demo.gif", save_all=True, append_images=imgs[1:], duration=50, loop=0)
print("Saved to aether_demo.gif")

env.close()
print("Done!")
