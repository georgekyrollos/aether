"""Multi-agent hide-and-seek environment.

This environment implements a hide-and-seek game where seeker agents
try to find hider agents within a time limit.
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from aether.core.base_env import AetherEnv
from aether.core.scene import SceneBuilder


class HideAndSeekEnv(AetherEnv):
    """Hide-and-seek environment with seekers and hiders.

    Features:
    - Configurable number of seekers and hiders
    - Movable boxes for building hiding spots
    - Preparation phase for hiders to hide
    - Seeking phase where seekers try to find hiders
    """

    def __init__(
        self,
        render_mode: Optional[str] = None,
        num_seekers: int = 1,
        num_hiders: int = 1,
        num_boxes: int = 3,
        arena_size: float = 10.0,
        prep_time: int = 100,
        seek_time: int = 400,
        max_episode_steps: int = 500,
    ):
        """Initialize hide-and-seek environment.

        Args:
            render_mode: Rendering mode
            num_seekers: Number of seeker agents
            num_hiders: Number of hider agents
            num_boxes: Number of movable boxes
            arena_size: Arena half-size
            prep_time: Steps for preparation phase
            seek_time: Steps for seeking phase
            max_episode_steps: Maximum episode length
        """
        self.num_seekers = num_seekers
        self.num_hiders = num_hiders
        self.num_boxes = num_boxes
        self.arena_size = arena_size
        self.prep_time = prep_time
        self.seek_time = seek_time

        self._phase = "prep"  # "prep" or "seek"
        self._found_hiders: set = set()

        super().__init__(
            render_mode=render_mode,
            max_episode_steps=max_episode_steps,
        )

    def _build_scene(self) -> str:
        """Build the hide-and-seek scene."""
        scene = SceneBuilder()

        scene.with_floor(size=self.arena_size, color="cloud")
        scene.with_walls(height=2.5, color="slate")
        scene.with_lighting("default")

        # Add seekers
        for i in range(self.num_seekers):
            angle = 2 * np.pi * i / self.num_seekers
            x = -self.arena_size * 0.7 * np.cos(angle)
            y = -self.arena_size * 0.7 * np.sin(angle)
            scene.add_agent(f"seeker_{i}", position=(x, y), color="coral", shape="capsule")

        # Add hiders
        for i in range(self.num_hiders):
            angle = 2 * np.pi * i / self.num_hiders + np.pi
            x = self.arena_size * 0.5 * np.cos(angle)
            y = self.arena_size * 0.5 * np.sin(angle)
            scene.add_agent(f"hider_{i}", position=(x, y), color="teal", shape="capsule")

        # Add movable boxes
        for i in range(self.num_boxes):
            angle = 2 * np.pi * i / self.num_boxes
            x = self.arena_size * 0.3 * np.cos(angle)
            y = self.arena_size * 0.3 * np.sin(angle)
            scene.add_box(
                position=(x, y, 0.6),
                size=0.5,
                color="gold",
                movable=True,
                name=f"box_{i}",
            )

        self._agents = scene.agents
        return scene.build()

    def _get_obs(self) -> np.ndarray:
        """Get observation."""
        obs = []

        # Seeker observations
        for i in range(self.num_seekers):
            agent = self._agents.get(f"seeker_{i}")
            if agent:
                obs.extend(agent.position)
                obs.extend(agent.velocity)

        # Hider observations (visible to hiders, hidden during seek phase for seekers)
        for i in range(self.num_hiders):
            agent = self._agents.get(f"hider_{i}")
            if agent:
                obs.extend(agent.position)
                obs.extend(agent.velocity)

        # Phase indicator
        obs.append(1.0 if self._phase == "seek" else 0.0)

        return np.array(obs, dtype=np.float32)

    def _compute_reward(self) -> float:
        """Compute reward based on phase and found hiders."""
        if self._phase == "prep":
            return 0.0

        # Reward seekers for finding hiders
        reward = len(self._found_hiders) * 10.0

        return reward

    def _is_terminated(self) -> bool:
        """Episode ends when all hiders are found."""
        return len(self._found_hiders) >= self.num_hiders

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment."""
        self._phase = "prep"
        self._found_hiders = set()
        return super().reset(**kwargs)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take a step."""
        result = super().step(action)

        # Update phase
        if self._step_count >= self.prep_time and self._phase == "prep":
            self._phase = "seek"

        # Check for found hiders (simple distance check)
        if self._phase == "seek":
            for si in range(self.num_seekers):
                seeker = self._agents.get(f"seeker_{si}")
                if seeker is None:
                    continue

                for hi in range(self.num_hiders):
                    if hi in self._found_hiders:
                        continue

                    hider = self._agents.get(f"hider_{hi}")
                    if hider is None:
                        continue

                    dist = np.linalg.norm(seeker.position[:2] - hider.position[:2])
                    if dist < 1.0:  # Found threshold
                        self._found_hiders.add(hi)

        return result
