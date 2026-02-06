"""Navigation and maze environments."""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from aether.core.base_env import AetherEnv
from aether.core.scene import SceneBuilder


class NavigationEnv(AetherEnv):
    """Navigation environment with obstacles.

    The agent must navigate from a start position to a goal position
    while avoiding obstacles.
    """

    def __init__(
        self,
        render_mode: Optional[str] = None,
        arena_size: float = 8.0,
        num_obstacles: int = 5,
        goal_radius: float = 0.5,
        max_episode_steps: int = 500,
    ):
        """Initialize navigation environment.

        Args:
            render_mode: Rendering mode
            arena_size: Arena half-size
            num_obstacles: Number of obstacles
            goal_radius: Radius for goal detection
            max_episode_steps: Maximum episode length
        """
        self.arena_size = arena_size
        self.num_obstacles = num_obstacles
        self.goal_radius = goal_radius

        self._goal_position = np.array([arena_size * 0.7, arena_size * 0.7, 0.5])
        self._start_position = np.array([-arena_size * 0.7, -arena_size * 0.7, 0.6])

        super().__init__(
            render_mode=render_mode,
            max_episode_steps=max_episode_steps,
        )

    def _build_scene(self) -> str:
        """Build the navigation scene."""
        scene = SceneBuilder()

        scene.with_floor(size=self.arena_size, color="cloud")
        scene.with_walls(height=2.0, color="slate")
        scene.with_lighting("default")

        # Add agent at start position
        scene.add_agent(
            "agent",
            position=(self._start_position[0], self._start_position[1]),
            color="coral",
            shape="capsule",
        )

        # Add goal marker (visual only)
        scene.add_cylinder(
            position=tuple(self._goal_position),
            radius=self.goal_radius,
            height=0.05,
            color="mint",
            name="goal",
        )

        # Add random obstacles
        np.random.seed(42)  # For reproducibility
        for i in range(self.num_obstacles):
            while True:
                x = np.random.uniform(-self.arena_size * 0.6, self.arena_size * 0.6)
                y = np.random.uniform(-self.arena_size * 0.6, self.arena_size * 0.6)

                # Don't place too close to start or goal
                dist_start = np.sqrt(
                    (x - self._start_position[0])**2 + (y - self._start_position[1])**2
                )
                dist_goal = np.sqrt(
                    (x - self._goal_position[0])**2 + (y - self._goal_position[1])**2
                )

                if dist_start > 1.5 and dist_goal > 1.5:
                    break

            scene.add_box(
                position=(x, y, 0.5),
                size=0.4,
                color="slate",
                movable=False,
                name=f"obstacle_{i}",
            )

        self._agents = scene.agents
        return scene.build()

    def _get_obs(self) -> np.ndarray:
        """Get observation including agent state and goal direction."""
        agent = self._agents.get("agent")

        if agent:
            pos = agent.position
            vel = agent.velocity
        else:
            pos = np.zeros(3)
            vel = np.zeros(3)

        # Direction to goal
        goal_dir = self._goal_position - pos
        goal_dist = np.linalg.norm(goal_dir[:2])
        if goal_dist > 0:
            goal_dir = goal_dir / goal_dist

        obs = np.concatenate([pos, vel, goal_dir, [goal_dist]])
        return obs.astype(np.float32)

    def _compute_reward(self) -> float:
        """Compute reward based on distance to goal."""
        agent = self._agents.get("agent")
        if agent is None:
            return 0.0

        dist = np.linalg.norm(agent.position[:2] - self._goal_position[:2])

        # Reward for reaching goal
        if dist < self.goal_radius:
            return 100.0

        # Small reward for getting closer (shaped reward)
        return -0.1 * dist

    def _is_terminated(self) -> bool:
        """Episode ends when agent reaches goal."""
        agent = self._agents.get("agent")
        if agent is None:
            return False

        dist = np.linalg.norm(agent.position[:2] - self._goal_position[:2])
        return dist < self.goal_radius


class MazeEnv(NavigationEnv):
    """Maze navigation environment.

    A more structured maze with walls forming corridors.
    """

    def __init__(
        self,
        render_mode: Optional[str] = None,
        maze_size: float = 10.0,
        max_episode_steps: int = 1000,
    ):
        """Initialize maze environment."""
        super().__init__(
            render_mode=render_mode,
            arena_size=maze_size,
            num_obstacles=0,  # We'll add walls instead
            max_episode_steps=max_episode_steps,
        )

    def _build_scene(self) -> str:
        """Build the maze scene with walls."""
        scene = SceneBuilder()

        scene.with_floor(size=self.arena_size, color="cloud")
        scene.with_walls(height=2.0, color="slate")
        scene.with_lighting("default")

        # Add agent
        scene.add_agent(
            "agent",
            position=(self._start_position[0], self._start_position[1]),
            color="coral",
            shape="capsule",
        )

        # Add goal
        scene.add_cylinder(
            position=tuple(self._goal_position),
            radius=self.goal_radius,
            height=0.05,
            color="mint",
            name="goal",
        )

        # Add simple maze walls
        wall_height = 1.5
        wall_color = "midnight"

        # Horizontal walls
        scene.add_box(
            position=(0, -3, wall_height / 2),
            size=0.15,
            color=wall_color,
            name="wall_h1",
        )
        scene.add_box(
            position=(-3, 2, wall_height / 2),
            size=0.15,
            color=wall_color,
            name="wall_h2",
        )
        scene.add_box(
            position=(3, 0, wall_height / 2),
            size=0.15,
            color=wall_color,
            name="wall_h3",
        )

        self._agents = scene.agents
        return scene.build()
