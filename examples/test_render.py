#!/usr/bin/env python3
"""Test rendering to image file."""

from aether.envs import ArenaEnv
import numpy as np

print("Creating environment...")
env = ArenaEnv(
    render_mode="rgb_array",
    num_agents=2,
    num_boxes=3,
    arena_size=5.0,  # Smaller arena for closer view
)

print("Resetting...")
obs, info = env.reset()

print("Stepping...")
for _ in range(20):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

print("Rendering frame...")
frame = env.render()

if frame is not None:
    print(f"Frame shape: {frame.shape}")
    from PIL import Image
    img = Image.fromarray(frame)
    img.save("aether_test.png")
    print("Saved to aether_test.png")
else:
    print("No frame rendered")

env.close()
print("Done!")
