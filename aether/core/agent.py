"""Agent abstraction for controllable entities in Aether environments."""

from dataclasses import dataclass, field
from typing import Tuple, Optional, List, Dict, Any
import numpy as np

from aether.theme.colors import get_color, color_to_string
from aether.theme.materials import create_colored_material


@dataclass
class AgentConfig:
    """Configuration for an agent's physical properties."""

    shape: str = "capsule"  # "capsule", "sphere", "box"
    radius: float = 0.3
    height: float = 0.8  # For capsule/cylinder
    mass: float = 10.0
    color: str = "coral"

    # Physics properties
    friction: Tuple[float, float, float] = (1.0, 0.005, 0.0001)
    damping: float = 0.1

    # Control properties
    max_force: float = 100.0
    max_velocity: float = 5.0


class Agent:
    """Physical agent in the environment.

    Represents a controllable entity with a physics body and policy interface.
    Agents can have different shapes (capsule, sphere, box) and are configured
    with Aether's visual theme.
    """

    def __init__(
        self,
        name: str,
        position: Tuple[float, float, float] = (0, 0, 0.5),
        config: Optional[AgentConfig] = None,
        shape: str = "capsule",
        color: str = "coral",
    ):
        """Initialize an agent.

        Args:
            name: Unique agent identifier
            position: Initial position (x, y, z)
            config: Agent configuration (overrides shape/color if provided)
            shape: Body shape ("capsule", "sphere", "box")
            color: Color name from palette
        """
        self.name = name
        self.initial_position = np.array(position, dtype=np.float32)

        if config is not None:
            self.config = config
        else:
            self.config = AgentConfig(shape=shape, color=color)

        # Runtime state (set by environment)
        self._model = None
        self._data = None
        self._body_id: Optional[int] = None
        self._geom_ids: List[int] = []
        self._joint_id: Optional[int] = None
        self._actuator_ids: List[int] = []

    @property
    def position(self) -> np.ndarray:
        """Get current position (x, y, z)."""
        if self._data is None or self._body_id is None:
            return self.initial_position.copy()
        return self._data.xpos[self._body_id].copy()

    @property
    def velocity(self) -> np.ndarray:
        """Get current linear velocity (vx, vy, vz)."""
        if self._data is None or self._body_id is None:
            return np.zeros(3, dtype=np.float32)
        return self._data.cvel[self._body_id, 3:6].copy()

    @property
    def orientation(self) -> np.ndarray:
        """Get current orientation as quaternion (w, x, y, z)."""
        if self._data is None or self._body_id is None:
            return np.array([1, 0, 0, 0], dtype=np.float32)
        return self._data.xquat[self._body_id].copy()

    @property
    def angular_velocity(self) -> np.ndarray:
        """Get current angular velocity (wx, wy, wz)."""
        if self._data is None or self._body_id is None:
            return np.zeros(3, dtype=np.float32)
        return self._data.cvel[self._body_id, :3].copy()

    def bind(self, model, data) -> None:
        """Bind agent to MuJoCo model and data.

        Called by the environment after model creation.

        Args:
            model: MuJoCo model
            data: MuJoCo data
        """
        import mujoco

        self._model = model
        self._data = data

        # Find body ID
        try:
            self._body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, self.name)
        except Exception:
            self._body_id = None

        # Find joint ID
        try:
            self._joint_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_joint"
            )
        except Exception:
            self._joint_id = None

        # Find actuator IDs
        self._actuator_ids = []
        for i in range(model.nu):
            actuator_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            if actuator_name and actuator_name.startswith(f"{self.name}_"):
                self._actuator_ids.append(i)

    def apply_action(self, action: np.ndarray) -> None:
        """Apply control action to the agent.

        Args:
            action: Control vector (typically 2D for x/y movement)
        """
        if self._data is None or not self._actuator_ids:
            return

        # Clip action to valid range
        action = np.clip(action, -1, 1)

        # Apply to actuators
        for i, act_id in enumerate(self._actuator_ids):
            if i < len(action):
                self._data.ctrl[act_id] = action[i] * self.config.max_force

    def reset(self, position: Optional[Tuple[float, float, float]] = None) -> None:
        """Reset agent to initial or specified position.

        Args:
            position: New position, or None to use initial position
        """
        if self._data is None or self._joint_id is None:
            return

        if position is None:
            position = self.initial_position

        # Get qpos address for this joint
        qpos_adr = self._model.jnt_qposadr[self._joint_id]

        # Set position (assuming freejoint: 3 pos + 4 quat)
        self._data.qpos[qpos_adr:qpos_adr + 3] = position
        self._data.qpos[qpos_adr + 3:qpos_adr + 7] = [1, 0, 0, 0]  # Identity quaternion

        # Zero velocities
        qvel_adr = self._model.jnt_dofadr[self._joint_id]
        self._data.qvel[qvel_adr:qvel_adr + 6] = 0

    def get_obs(self) -> Dict[str, np.ndarray]:
        """Get observation dictionary for this agent.

        Returns:
            Dictionary with position, velocity, orientation
        """
        return {
            "position": self.position,
            "velocity": self.velocity,
            "orientation": self.orientation,
            "angular_velocity": self.angular_velocity,
        }

    def generate_xml(self) -> Tuple[str, str, str]:
        """Generate MJCF XML for this agent.

        Returns:
            Tuple of (body_xml, actuator_xml, sensor_xml)
        """
        pos_str = " ".join(f"{v:.3f}" for v in self.initial_position)
        mat_name = f"{self.name}_material"

        # Generate material
        material = create_colored_material(mat_name, self.config.color, "soft")
        material_xml = material.to_xml()

        # Generate geometry based on shape
        if self.config.shape == "capsule":
            geom_xml = (
                f'<geom name="{self.name}_geom" type="capsule" '
                f'size="{self.config.radius:.3f} {self.config.height/2:.3f}" '
                f'material="{mat_name}" mass="{self.config.mass:.1f}" '
                f'friction="{self.config.friction[0]} {self.config.friction[1]} {self.config.friction[2]}"/>'
            )
        elif self.config.shape == "sphere":
            geom_xml = (
                f'<geom name="{self.name}_geom" type="sphere" '
                f'size="{self.config.radius:.3f}" '
                f'material="{mat_name}" mass="{self.config.mass:.1f}" '
                f'friction="{self.config.friction[0]} {self.config.friction[1]} {self.config.friction[2]}"/>'
            )
        else:  # box
            size = self.config.radius
            geom_xml = (
                f'<geom name="{self.name}_geom" type="box" '
                f'size="{size:.3f} {size:.3f} {self.config.height/2:.3f}" '
                f'material="{mat_name}" mass="{self.config.mass:.1f}" '
                f'friction="{self.config.friction[0]} {self.config.friction[1]} {self.config.friction[2]}"/>'
            )

        # Body with freejoint for movement
        body_xml = f'''<body name="{self.name}" pos="{pos_str}">
            <freejoint name="{self.name}_joint"/>
            {geom_xml}
        </body>'''

        # Actuators for x/y force control
        actuator_xml = f'''<motor name="{self.name}_force_x" joint="{self.name}_joint" gear="1 0 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>
        <motor name="{self.name}_force_y" joint="{self.name}_joint" gear="0 1 0 0 0 0" ctrllimited="true" ctrlrange="-1 1"/>'''

        # Sensors
        sensor_xml = f'''<framepos name="{self.name}_pos" objtype="body" objname="{self.name}"/>
        <framequat name="{self.name}_quat" objtype="body" objname="{self.name}"/>
        <framelinvel name="{self.name}_vel" objtype="body" objname="{self.name}"/>'''

        return body_xml, actuator_xml, sensor_xml, material_xml

    def __repr__(self) -> str:
        return f"Agent(name='{self.name}', shape='{self.config.shape}', color='{self.config.color}')"
