# Aether

AI Agent Training Environment Framework - A modular, visually polished environment for training, running, and testing AI agents.

Built on Python + MuJoCo + Gymnasium with a clean, colorful aesthetic inspired by OpenAI's hide-and-seek experiment.

## Features

- **Clean Visual Style**: Vibrant, flat colors with soft lighting - no harsh shadows or textures
- **Modular Design**: Easy-to-use scene builder and agent abstractions
- **Gymnasium Compatible**: Standard RL interface for seamless integration with training libraries
- **Multi-Agent Support**: Built for scenarios with multiple interacting agents

## Installation

```bash
pip install -e .
```

For training examples with PyTorch:
```bash
pip install -e ".[train]"
```

## Quick Start

```python
from aether.envs import ArenaEnv

# Create environment
env = ArenaEnv(render_mode="human")

# Run with random actions
obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

## Using the Scene Builder

```python
from aether.core.scene import SceneBuilder

scene = (
    SceneBuilder()
    .with_floor(size=10, color="cloud")
    .with_walls(height=2)
    .add_agent("seeker", position=[0, 0], color="coral")
    .add_agent("hider", position=[5, 5], color="teal")
    .add_box(position=[3, 3], size=1, movable=True, color="gold")
    .build()
)
```

## Color Palette

| Name | RGB | Use Case |
|------|-----|----------|
| `coral` | (1.0, 0.4, 0.4) | Agent type A |
| `teal` | (0.2, 0.8, 0.7) | Agent type B |
| `gold` | (1.0, 0.8, 0.2) | Interactive objects |
| `slate` | (0.4, 0.45, 0.5) | Obstacles/walls |
| `cloud` | (0.95, 0.95, 0.97) | Floor/background |
| `midnight` | (0.15, 0.15, 0.2) | Contrast elements |

## Examples

```bash
# Visualize the arena environment
python examples/visualize_env.py

# Run a random agent
python examples/random_agent.py

# Train with PPO (requires [train] extras)
python examples/train_ppo.py
```

## Project Structure

```
aether/
├── core/           # Base environment, agent, scene builder
├── theme/          # Colors, materials, lighting
├── envs/           # Environment implementations
├── objects/        # Primitives, obstacles, interactables
└── utils/          # XML builder, recording, visualization
```

## License

MIT
