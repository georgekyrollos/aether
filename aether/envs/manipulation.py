"""Object manipulation environments."""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from aether.core.base_env import AetherEnv
from aether.core.scene import SceneBuilder


class ManipulationEnv(AetherEnv):
    """Object manipulation environment.

    The agent must push objects to target locations.
    """

    def __init__(
        self,
        render_mode: Optional[str] = None,
        arena_size: float = 6.0,
        num_objects: int = 1,
        max_episode_steps: int = 500,
    ):
        """Initialize manipulation environment.

        Args:
            render_mode: Rendering mode
            arena_size: Arena half-size
            num_objects: Number of objects to manipulate
            max_episode_steps: Maximum episode length
        """
        self.arena_size = arena_size
        self.num_objects = num_objects

        self._target_positions: list = []
        self._object_names: list = []

        super().__init__(
            render_mode=render_mode,
            max_episode_steps=max_episode_steps,
        )

    def _build_scene(self) -> str:
        """Build the manipulation scene."""
        scene = SceneBuilder()

        scene.with_floor(size=self.arena_size, color="cloud")
        scene.with_walls(height=1.5, color="slate")
        scene.with_lighting("default")

        # Add agent at center
        scene.add_agent("agent", position=(0, 0), color="coral", shape="capsule")

        # Add objects to manipulate
        for i in range(self.num_objects):
            angle = 2 * np.pi * i / max(self.num_objects, 1) + np.pi / 4
            r = self.arena_size * 0.3

            obj_x = r * np.cos(angle)
            obj_y = r * np.sin(angle)

            scene.add_box(
                position=(obj_x, obj_y, 0.5),
                size=0.3,
                color="gold",
                movable=True,
                mass=2.0,
                name=f"object_{i}",
            )
            self._object_names.append(f"object_{i}")

            # Target position (opposite side)
            target_x = -obj_x
            target_y = -obj_y
            self._target_positions.append(np.array([target_x, target_y, 0.5]))

            # Visual target marker
            scene.add_cylinder(
                position=(target_x, target_y, 0.05),
                radius=0.4,
                height=0.02,
                color="mint",
                name=f"target_{i}",
            )

        self._agents = scene.agents
        return scene.build()

    def _get_object_position(self, idx: int) -> np.ndarray:
        """Get position of an object."""
        import mujoco

        name = self._object_names[idx]
        try:
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            return self.data.xpos[body_id].copy()
        except Exception:
            return np.zeros(3)

    def _get_obs(self) -> np.ndarray:
        """Get observation."""
        agent = self._agents.get("agent")

        obs = []

        # Agent state
        if agent:
            obs.extend(agent.position)
            obs.extend(agent.velocity)
        else:
            obs.extend([0] * 6)

        # Object positions and target directions
        for i in range(self.num_objects):
            obj_pos = self._get_object_position(i)
            target_pos = self._target_positions[i]

            obs.extend(obj_pos)
            obs.extend(target_pos - obj_pos)  # Direction to target

        return np.array(obs, dtype=np.float32)

    def _compute_reward(self) -> float:
        """Compute reward based on object distances to targets."""
        total_reward = 0.0

        for i in range(self.num_objects):
            obj_pos = self._get_object_position(i)
            target_pos = self._target_positions[i]

            dist = np.linalg.norm(obj_pos[:2] - target_pos[:2])

            # Reward for proximity to target
            if dist < 0.5:
                total_reward += 10.0  # Reached target
            else:
                total_reward -= 0.1 * dist  # Shaped reward

        return total_reward

    def _is_terminated(self) -> bool:
        """Episode ends when all objects reach targets."""
        for i in range(self.num_objects):
            obj_pos = self._get_object_position(i)
            target_pos = self._target_positions[i]

            dist = np.linalg.norm(obj_pos[:2] - target_pos[:2])
            if dist >= 0.5:
                return False

        return True


class PushEnv(ManipulationEnv):
    """Simple pushing task - push a single object to a target."""

    def __init__(
        self,
        render_mode: Optional[str] = None,
        arena_size: float = 5.0,
        max_episode_steps: int = 300,
    ):
        """Initialize push environment."""
        super().__init__(
            render_mode=render_mode,
            arena_size=arena_size,
            num_objects=1,
            max_episode_steps=max_episode_steps,
        )
