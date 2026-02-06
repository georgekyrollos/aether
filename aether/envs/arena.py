"""Simple open arena environment for testing and validation."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from aether.core.base_env import AetherEnv
from aether.core.scene import SceneBuilder
from aether.core.agent import Agent


class ArenaEnv(AetherEnv):
    """A simple open arena environment.

    Features:
    - Flat floor with boundary walls
    - Configurable number of agents (1-4)
    - Optional movable box objects
    - Multiple camera presets

    This is the foundational environment for testing the Aether framework.
    """

    def __init__(
        self,
        render_mode: Optional[str] = None,
        num_agents: int = 1,
        num_boxes: int = 0,
        arena_size: float = 8.0,
        with_walls: bool = True,
        lighting_preset: str = "default",
        max_episode_steps: int = 1000,
    ):
        """Initialize the arena environment.

        Args:
            render_mode: "human" or "rgb_array"
            num_agents: Number of agents (1-4)
            num_boxes: Number of movable boxes
            arena_size: Half-size of the arena
            with_walls: Whether to include boundary walls
            lighting_preset: Lighting preset name
            max_episode_steps: Maximum steps per episode
        """
        self.num_agents = min(max(num_agents, 1), 4)
        self.num_boxes = num_boxes
        self.arena_size = arena_size
        self.with_walls = with_walls

        # Agent spawn positions (for 1-4 agents)
        self._spawn_positions = [
            (0, 0),  # Center
            (-3, -3),  # Bottom-left
            (3, 3),  # Top-right
            (-3, 3),  # Top-left
        ]

        # Agent colors
        self._agent_colors = ["coral", "teal", "gold", "lavender"]

        super().__init__(
            render_mode=render_mode,
            lighting_preset=lighting_preset,
            max_episode_steps=max_episode_steps,
        )

    def _build_scene(self) -> str:
        """Build the arena scene."""
        scene = SceneBuilder()

        # Add floor
        scene.with_floor(size=self.arena_size, color="cloud")

        # Add walls if requested
        if self.with_walls:
            scene.with_walls(height=2.0, color="slate")

        # Set lighting
        scene.with_lighting(self.lighting_preset)

        # Add agents
        for i in range(self.num_agents):
            name = f"agent_{i}"
            pos = self._spawn_positions[i]
            color = self._agent_colors[i]
            scene.add_agent(name, position=pos, color=color, shape="capsule")

        # Add movable boxes
        for i in range(self.num_boxes):
            # Spread boxes around the arena
            angle = 2 * np.pi * i / max(self.num_boxes, 1)
            radius = self.arena_size * 0.4
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)
            z = 0.6  # Above floor

            scene.add_box(
                position=(x, y, z),
                size=0.4,
                color="gold",
                movable=True,
                mass=3.0,
                name=f"box_{i}",
            )

        # Add cameras - close for good detail
        scene.add_camera("overhead", pos=(0, 0, 8), target=(0, 0, 0), fovy=70)
        scene.add_camera("isometric", pos=(6, 6, 5), target=(0, 0, 0.5), fovy=60)
        scene.add_camera("side", pos=(8, 0, 3), target=(0, 0, 0.5), fovy=55)
        scene.add_camera("close", pos=(4, 4, 3), target=(0, 0, 0.5), fovy=70)

        # Store agents reference
        self._agents = scene.agents

        return scene.build()

    def _get_obs(self) -> np.ndarray:
        """Get observation for all agents.

        Observation includes for each agent:
        - Position (x, y, z)
        - Velocity (vx, vy, vz)

        For boxes:
        - Position (x, y, z)

        Returns:
            Flat observation array
        """
        obs_parts = []

        # Agent observations
        for i in range(self.num_agents):
            agent = self._agents.get(f"agent_{i}")
            if agent:
                obs_parts.extend(agent.position)
                obs_parts.extend(agent.velocity)
            else:
                obs_parts.extend([0] * 6)

        # Box observations (positions only)
        for i in range(self.num_boxes):
            box_name = f"box_{i}"
            try:
                import mujoco
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, box_name)
                if body_id >= 0:
                    obs_parts.extend(self.data.xpos[body_id])
                else:
                    obs_parts.extend([0, 0, 0])
            except Exception:
                obs_parts.extend([0, 0, 0])

        return np.array(obs_parts, dtype=np.float32)

    def _compute_reward(self) -> float:
        """Compute reward.

        Default: no reward (exploration environment).
        Override this for specific tasks.
        """
        return 0.0

    def _is_terminated(self) -> bool:
        """Check if episode should terminate.

        Default: never terminates (use max_episode_steps for truncation).
        """
        return False

    def _get_info(self) -> Dict[str, Any]:
        """Get info dictionary."""
        info = super()._get_info()

        # Add agent positions
        for i in range(self.num_agents):
            agent = self._agents.get(f"agent_{i}")
            if agent:
                info[f"agent_{i}_position"] = agent.position.tolist()

        return info

    def set_agent_position(
        self, agent_idx: int, position: Tuple[float, float, float]
    ) -> None:
        """Set an agent's position directly.

        Args:
            agent_idx: Agent index
            position: New position (x, y, z)
        """
        agent = self._agents.get(f"agent_{agent_idx}")
        if agent:
            agent.reset(position)

    def get_agent_positions(self) -> List[np.ndarray]:
        """Get all agent positions.

        Returns:
            List of position arrays
        """
        positions = []
        for i in range(self.num_agents):
            agent = self._agents.get(f"agent_{i}")
            if agent:
                positions.append(agent.position)
            else:
                positions.append(np.zeros(3))
        return positions


class MultiAgentArenaEnv(ArenaEnv):
    """Arena environment with multi-agent action interface.

    Actions are organized as [agent_0_x, agent_0_y, agent_1_x, agent_1_y, ...].
    """

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take a step with multi-agent actions.

        Args:
            action: Flat action array with 2 values per agent

        Returns:
            Standard Gymnasium step output
        """
        # Reshape to per-agent actions if needed
        action = np.asarray(action, dtype=np.float32).flatten()

        # Call parent step
        return super().step(action)

    def step_agents(
        self, actions: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take a step with named agent actions.

        Args:
            actions: Dictionary mapping agent names to action arrays

        Returns:
            Standard Gymnasium step output
        """
        # Build flat action array
        flat_action = np.zeros(self.num_agents * 2, dtype=np.float32)

        for i in range(self.num_agents):
            agent_name = f"agent_{i}"
            if agent_name in actions:
                flat_action[i * 2 : i * 2 + 2] = actions[agent_name][:2]

        return self.step(flat_action)
