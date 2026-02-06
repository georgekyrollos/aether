"""Base Gymnasium environment class for Aether."""

from typing import Any, Dict, List, Optional, Tuple, Union
from abc import abstractmethod
import numpy as np

import gymnasium as gym
from gymnasium import spaces

from aether.core.agent import Agent
from aether.core.scene import SceneBuilder
from aether.core.renderer import RendererConfig, RenderContext
from aether.theme.lighting import get_lighting_xml


class AetherEnv(gym.Env):
    """Base environment class with Aether theming and conventions.

    Extends gymnasium.Env with:
    - Automatic Aether visual styling (lighting, materials, colors)
    - Built-in agent management
    - Scene building utilities
    - Multiple camera support

    Subclasses should override:
    - _build_scene(): Define the environment's MJCF XML
    - _get_obs(): Define the observation
    - _compute_reward(): Define the reward function
    - _is_terminated(): Define episode termination
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 60,
    }

    def __init__(
        self,
        render_mode: Optional[str] = None,
        lighting_preset: str = "default",
        renderer_config: Optional[RendererConfig] = None,
        max_episode_steps: int = 1000,
    ):
        """Initialize the Aether environment.

        Args:
            render_mode: "human" for window, "rgb_array" for offscreen
            lighting_preset: Lighting preset name
            renderer_config: Custom renderer configuration
            max_episode_steps: Maximum steps per episode
        """
        super().__init__()

        self.render_mode = render_mode
        self.lighting_preset = lighting_preset
        self.renderer_config = renderer_config or RendererConfig()
        self.max_episode_steps = max_episode_steps

        # Will be set during _setup_simulation
        self.model = None
        self.data = None
        self._viewer = None
        self._render_context: Optional[RenderContext] = None

        # Agent management
        self._agents: Dict[str, Agent] = {}

        # Episode state
        self._step_count = 0

        # Build the scene and setup simulation
        self._setup_simulation()

        # Define action and observation spaces (after simulation setup)
        self.action_space = self._define_action_space()
        self.observation_space = self._define_observation_space()

    def _setup_simulation(self) -> None:
        """Initialize MuJoCo model and data from scene XML."""
        import mujoco

        # Get scene XML from subclass
        xml_string = self._build_scene()

        # Create MuJoCo model
        self.model = mujoco.MjModel.from_xml_string(xml_string)
        self.data = mujoco.MjData(self.model)

        # Bind agents to model/data
        for agent in self._agents.values():
            agent.bind(self.model, self.data)

    @abstractmethod
    def _build_scene(self) -> str:
        """Build the MJCF XML for the environment.

        Returns:
            Complete MJCF XML string

        Example:
            scene = (
                SceneBuilder()
                .with_floor(size=10)
                .with_walls()
                .add_agent("agent1", position=(0, 0))
                .build()
            )
            self._agents = scene.agents
            return scene.build()
        """
        raise NotImplementedError

    def _define_action_space(self) -> spaces.Space:
        """Define the action space.

        Default: Continuous Box space based on number of actuators.

        Returns:
            Gymnasium Space
        """
        n_actuators = self.model.nu
        return spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(n_actuators,),
            dtype=np.float32,
        )

    def _define_observation_space(self) -> spaces.Space:
        """Define the observation space.

        Default: Box space matching _get_obs() output.

        Returns:
            Gymnasium Space
        """
        # Get sample observation to determine shape
        sample_obs = self._get_obs()
        return spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=sample_obs.shape,
            dtype=np.float32,
        )

    @abstractmethod
    def _get_obs(self) -> np.ndarray:
        """Get the current observation.

        Returns:
            Observation array
        """
        raise NotImplementedError

    def _compute_reward(self) -> float:
        """Compute the reward for the current state.

        Default: Returns 0. Override for task-specific rewards.

        Returns:
            Scalar reward
        """
        return 0.0

    def _is_terminated(self) -> bool:
        """Check if the episode should terminate.

        Default: Never terminates. Override for task-specific termination.

        Returns:
            True if episode should end
        """
        return False

    def _is_truncated(self) -> bool:
        """Check if episode should be truncated (time limit).

        Returns:
            True if max steps reached
        """
        return self._step_count >= self.max_episode_steps

    def _get_info(self) -> Dict[str, Any]:
        """Get additional info for the step.

        Returns:
            Info dictionary
        """
        return {"step_count": self._step_count}

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment to initial state.

        Args:
            seed: Random seed
            options: Additional reset options

        Returns:
            Tuple of (observation, info)
        """
        super().reset(seed=seed)

        import mujoco

        # Reset simulation state
        mujoco.mj_resetData(self.model, self.data)

        # Reset agents to initial positions
        for agent in self._agents.values():
            agent.reset()

        # Reset episode counter
        self._step_count = 0

        # Forward simulation to update derived quantities
        mujoco.mj_forward(self.model, self.data)

        return self._get_obs(), self._get_info()

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take a step in the environment.

        Args:
            action: Action to take

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        import mujoco

        # Apply action to actuators
        action = np.asarray(action, dtype=np.float32)
        np.clip(action, -1, 1, out=action)
        self.data.ctrl[:] = action * self.model.actuator_ctrlrange[:, 1]

        # Step simulation
        mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        # Get results
        obs = self._get_obs()
        reward = self._compute_reward()
        terminated = self._is_terminated()
        truncated = self._is_truncated()
        info = self._get_info()

        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        """Render the environment.

        Returns:
            RGB array if render_mode is "rgb_array", None otherwise
        """
        if self.render_mode is None:
            return None

        if self.render_mode == "human":
            return self._render_human()
        elif self.render_mode == "rgb_array":
            return self._render_rgb_array()

        return None

    def _render_human(self) -> None:
        """Render to a window for human viewing."""
        import mujoco.viewer

        if self._viewer is None:
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)

        self._viewer.sync()

    def _render_rgb_array(self) -> np.ndarray:
        """Render to an RGB array.

        Returns:
            RGB image array
        """
        if self._render_context is None:
            self._render_context = RenderContext(self.model, self.renderer_config)

        return self._render_context.render_frame(self.data)

    def close(self) -> None:
        """Clean up environment resources."""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

        if self._render_context is not None:
            self._render_context.close()
            self._render_context = None

    def get_agent(self, name: str) -> Optional[Agent]:
        """Get an agent by name.

        Args:
            name: Agent name

        Returns:
            Agent instance or None
        """
        return self._agents.get(name)

    @property
    def agents(self) -> Dict[str, Agent]:
        """Get all agents."""
        return self._agents

    @property
    def dt(self) -> float:
        """Get simulation timestep."""
        return self.model.opt.timestep

    @property
    def time(self) -> float:
        """Get simulation time."""
        return self.data.time
