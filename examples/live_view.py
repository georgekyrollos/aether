#!/usr/bin/env python3
"""Live viewer for Aether environment using matplotlib."""

import matplotlib.pyplot as plt
from aether.envs import ArenaEnv

print("Creating environment...")
env = ArenaEnv(
    render_mode="rgb_array",
    num_agents=2,
    num_boxes=3,
    arena_size=5.0,
)

print("Starting live view... (close window to exit)")

# Set up matplotlib for live display
plt.ion()
fig, ax = plt.subplots(figsize=(12, 7))
ax.axis('off')

obs, info = env.reset()
frame = env.render()
img_display = ax.imshow(frame)
plt.tight_layout()

try:
    step = 0
    while plt.fignum_exists(fig.number):
        # Random actions
        action = env.action_space.sample() * 0.7
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            obs, info = env.reset()

        # Update display every few frames
        if step % 2 == 0:
            frame = env.render()
            img_display.set_data(frame)
            fig.canvas.draw_idle()
            fig.canvas.flush_events()

        step += 1
        plt.pause(0.01)

except KeyboardInterrupt:
    print("\nStopped by user")

env.close()
plt.close()
print("Done!")
