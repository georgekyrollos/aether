"""Scene builder for constructing Aether environments with a fluent API."""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import math

from aether.core.agent import Agent, AgentConfig
from aether.theme.lighting import get_lighting_xml
from aether.theme.materials import create_colored_material


@dataclass
class SceneConfig:
    """Configuration for scene defaults."""

    floor_size: float = 10.0
    floor_color: str = "cloud"
    wall_height: float = 2.0
    wall_thickness: float = 0.2
    wall_color: str = "slate"
    lighting_preset: str = "default"
    timestep: float = 0.002
    gravity: Tuple[float, float, float] = (0, 0, -9.81)


class SceneBuilder:
    """Fluent API for constructing Aether environments.

    Example:
        scene = (
            SceneBuilder()
            .with_floor(size=10, color="cloud")
            .with_walls(height=2)
            .add_agent("seeker", position=[0, 0], color="coral")
            .add_agent("hider", position=[5, 5], color="teal")
            .add_box(position=[3, 3], size=1, movable=True, color="gold")
            .build()
        )
    """

    def __init__(self, config: Optional[SceneConfig] = None):
        """Initialize the scene builder.

        Args:
            config: Scene configuration, or None for defaults
        """
        self.config = config or SceneConfig()

        # Scene elements
        self._agents: Dict[str, Agent] = {}
        self._bodies: List[str] = []
        self._actuators: List[str] = []
        self._sensors: List[str] = []
        self._materials: List[str] = []

        # Floor and walls
        self._floor_xml: str = ""
        self._walls_xml: List[str] = []

        # Lighting
        self._lighting_xml: str = ""

        # Cameras
        self._cameras: List[str] = []

        # Object counter for unique names
        self._object_count: int = 0

    def with_floor(
        self,
        size: float = 10.0,
        color: str = "cloud",
        thickness: float = 0.1,
    ) -> "SceneBuilder":
        """Add a floor to the scene.

        Args:
            size: Floor half-size (extends from -size to +size)
            color: Color name from palette
            thickness: Floor thickness

        Returns:
            Self for chaining
        """
        self.config.floor_size = size
        self.config.floor_color = color

        mat = create_colored_material("floor_material", color, "matte")
        self._materials.append(mat.to_xml())

        self._floor_xml = f'''<body name="floor" pos="0 0 0">
            <geom type="box" size="{size:.2f} {size:.2f} {thickness:.3f}" material="floor_material" contype="1" conaffinity="1"/>
        </body>'''

        return self

    def with_walls(
        self,
        height: float = 2.0,
        thickness: float = 0.2,
        color: str = "slate",
    ) -> "SceneBuilder":
        """Add boundary walls around the floor.

        Args:
            height: Wall height
            thickness: Wall thickness
            color: Color name from palette

        Returns:
            Self for chaining
        """
        self.config.wall_height = height
        self.config.wall_thickness = thickness
        self.config.wall_color = color

        size = self.config.floor_size
        half_height = height / 2
        half_thick = thickness / 2

        mat = create_colored_material("wall_material", color, "matte")
        self._materials.append(mat.to_xml())

        # Four walls around the perimeter
        walls = [
            # North wall
            ("wall_north", (0, size, half_height), (size + half_thick, half_thick, half_height)),
            # South wall
            ("wall_south", (0, -size, half_height), (size + half_thick, half_thick, half_height)),
            # East wall
            ("wall_east", (size, 0, half_height), (half_thick, size + half_thick, half_height)),
            # West wall
            ("wall_west", (-size, 0, half_height), (half_thick, size + half_thick, half_height)),
        ]

        for name, pos, wall_size in walls:
            pos_str = " ".join(f"{v:.3f}" for v in pos)
            size_str = " ".join(f"{v:.3f}" for v in wall_size)
            wall_xml = f'''<body name="{name}" pos="{pos_str}">
            <geom type="box" size="{size_str}" material="wall_material" contype="1" conaffinity="1"/>
        </body>'''
            self._walls_xml.append(wall_xml)

        return self

    def with_lighting(self, preset: str = "default") -> "SceneBuilder":
        """Set the lighting preset.

        Args:
            preset: Lighting preset name

        Returns:
            Self for chaining
        """
        self.config.lighting_preset = preset
        self._lighting_xml = get_lighting_xml(preset)
        return self

    def add_agent(
        self,
        name: str,
        position: Tuple[float, float] = (0, 0),
        shape: str = "capsule",
        color: str = "coral",
        height: float = 0.8,
        radius: float = 0.3,
        mass: float = 10.0,
    ) -> "SceneBuilder":
        """Add an agent to the scene.

        Args:
            name: Unique agent identifier
            position: Initial position (x, y) - z is auto-calculated
            shape: Body shape ("capsule", "sphere", "box")
            color: Color name from palette
            height: Agent height
            radius: Agent radius
            mass: Agent mass

        Returns:
            Self for chaining
        """
        # Calculate z position based on shape
        if shape == "sphere":
            z = radius + 0.1  # Sphere sits on ground
        else:
            z = height / 2 + radius + 0.1  # Capsule/box

        pos_3d = (position[0], position[1], z)

        config = AgentConfig(
            shape=shape,
            radius=radius,
            height=height,
            mass=mass,
            color=color,
        )

        agent = Agent(name, position=pos_3d, config=config)
        self._agents[name] = agent

        # Generate XML
        body_xml, actuator_xml, sensor_xml, material_xml = agent.generate_xml()
        self._bodies.append(body_xml)
        self._actuators.append(actuator_xml)
        self._sensors.append(sensor_xml)
        self._materials.append(material_xml)

        return self

    def add_box(
        self,
        position: Tuple[float, float, float],
        size: float = 0.5,
        color: str = "gold",
        movable: bool = False,
        mass: float = 1.0,
        name: Optional[str] = None,
    ) -> "SceneBuilder":
        """Add a box object to the scene.

        Args:
            position: Position (x, y, z)
            size: Box half-size (uniform)
            color: Color name from palette
            movable: If True, box can be pushed
            mass: Box mass (for movable boxes)
            name: Optional name, auto-generated if None

        Returns:
            Self for chaining
        """
        if name is None:
            name = f"box_{self._object_count}"
            self._object_count += 1

        mat_name = f"{name}_material"
        mat = create_colored_material(mat_name, color, "soft")
        self._materials.append(mat.to_xml())

        pos_str = " ".join(f"{v:.3f}" for v in position)
        size_str = f"{size:.3f} {size:.3f} {size:.3f}"

        joint_xml = f'<freejoint name="{name}_joint"/>' if movable else ""
        mass_attr = f'mass="{mass}"' if movable else ""

        body_xml = f'''<body name="{name}" pos="{pos_str}">
            {joint_xml}
            <geom type="box" size="{size_str}" material="{mat_name}" {mass_attr} contype="1" conaffinity="1"/>
        </body>'''

        self._bodies.append(body_xml)
        return self

    def add_sphere(
        self,
        position: Tuple[float, float, float],
        radius: float = 0.3,
        color: str = "mint",
        movable: bool = False,
        mass: float = 1.0,
        name: Optional[str] = None,
    ) -> "SceneBuilder":
        """Add a sphere object to the scene.

        Args:
            position: Position (x, y, z)
            radius: Sphere radius
            color: Color name from palette
            movable: If True, sphere can roll
            mass: Sphere mass (for movable spheres)
            name: Optional name, auto-generated if None

        Returns:
            Self for chaining
        """
        if name is None:
            name = f"sphere_{self._object_count}"
            self._object_count += 1

        mat_name = f"{name}_material"
        mat = create_colored_material(mat_name, color, "soft")
        self._materials.append(mat.to_xml())

        pos_str = " ".join(f"{v:.3f}" for v in position)

        joint_xml = f'<freejoint name="{name}_joint"/>' if movable else ""
        mass_attr = f'mass="{mass}"' if movable else ""

        body_xml = f'''<body name="{name}" pos="{pos_str}">
            {joint_xml}
            <geom type="sphere" size="{radius:.3f}" material="{mat_name}" {mass_attr} contype="1" conaffinity="1"/>
        </body>'''

        self._bodies.append(body_xml)
        return self

    def add_cylinder(
        self,
        position: Tuple[float, float, float],
        radius: float = 0.3,
        height: float = 0.5,
        color: str = "lavender",
        movable: bool = False,
        mass: float = 1.0,
        name: Optional[str] = None,
    ) -> "SceneBuilder":
        """Add a cylinder object to the scene.

        Args:
            position: Position (x, y, z)
            radius: Cylinder radius
            height: Cylinder half-height
            color: Color name from palette
            movable: If True, cylinder can roll
            mass: Cylinder mass
            name: Optional name, auto-generated if None

        Returns:
            Self for chaining
        """
        if name is None:
            name = f"cylinder_{self._object_count}"
            self._object_count += 1

        mat_name = f"{name}_material"
        mat = create_colored_material(mat_name, color, "soft")
        self._materials.append(mat.to_xml())

        pos_str = " ".join(f"{v:.3f}" for v in position)

        joint_xml = f'<freejoint name="{name}_joint"/>' if movable else ""
        mass_attr = f'mass="{mass}"' if movable else ""

        body_xml = f'''<body name="{name}" pos="{pos_str}">
            {joint_xml}
            <geom type="cylinder" size="{radius:.3f} {height:.3f}" material="{mat_name}" {mass_attr} contype="1" conaffinity="1"/>
        </body>'''

        self._bodies.append(body_xml)
        return self

    def add_ramp(
        self,
        position: Tuple[float, float, float],
        length: float = 2.0,
        width: float = 1.0,
        height: float = 0.5,
        angle: float = 0,
        color: str = "slate",
        name: Optional[str] = None,
    ) -> "SceneBuilder":
        """Add a ramp to the scene.

        Args:
            position: Position of ramp base (x, y, z)
            length: Ramp length
            width: Ramp width
            height: Ramp height at top
            angle: Rotation around z-axis in degrees
            color: Color name from palette
            name: Optional name

        Returns:
            Self for chaining
        """
        if name is None:
            name = f"ramp_{self._object_count}"
            self._object_count += 1

        mat_name = f"{name}_material"
        mat = create_colored_material(mat_name, color, "matte")
        self._materials.append(mat.to_xml())

        # Calculate ramp geometry
        slope_angle = math.degrees(math.atan2(height, length))
        slope_length = math.sqrt(length**2 + height**2) / 2
        thickness = 0.05

        # Position at center of ramp
        cx = position[0] + length / 2
        cy = position[1]
        cz = position[2] + height / 2

        pos_str = f"{cx:.3f} {cy:.3f} {cz:.3f}"
        euler_str = f"0 {-slope_angle:.1f} {angle:.1f}"
        size_str = f"{slope_length:.3f} {width/2:.3f} {thickness:.3f}"

        body_xml = f'''<body name="{name}" pos="{pos_str}" euler="{euler_str}">
            <geom type="box" size="{size_str}" material="{mat_name}" contype="1" conaffinity="1"/>
        </body>'''

        self._bodies.append(body_xml)
        return self

    def add_platform(
        self,
        position: Tuple[float, float, float],
        size: Tuple[float, float] = (2.0, 2.0),
        thickness: float = 0.1,
        color: str = "slate",
        name: Optional[str] = None,
    ) -> "SceneBuilder":
        """Add a raised platform to the scene.

        Args:
            position: Platform center position (x, y, z)
            size: Platform size (width, depth)
            thickness: Platform thickness
            color: Color name from palette
            name: Optional name

        Returns:
            Self for chaining
        """
        if name is None:
            name = f"platform_{self._object_count}"
            self._object_count += 1

        mat_name = f"{name}_material"
        mat = create_colored_material(mat_name, color, "matte")
        self._materials.append(mat.to_xml())

        pos_str = " ".join(f"{v:.3f}" for v in position)
        size_str = f"{size[0]/2:.3f} {size[1]/2:.3f} {thickness:.3f}"

        body_xml = f'''<body name="{name}" pos="{pos_str}">
            <geom type="box" size="{size_str}" material="{mat_name}" contype="1" conaffinity="1"/>
        </body>'''

        self._bodies.append(body_xml)
        return self

    def add_camera(
        self,
        name: str,
        pos: Tuple[float, float, float],
        target: Tuple[float, float, float] = (0, 0, 0),
        fovy: float = 45,
    ) -> "SceneBuilder":
        """Add a camera to the scene.

        Args:
            name: Camera name
            pos: Camera position
            target: Point camera looks at
            fovy: Vertical field of view in degrees

        Returns:
            Self for chaining
        """
        import numpy as np

        pos_arr = np.array(pos)
        target_arr = np.array(target)

        # Calculate forward direction (from camera to target)
        forward = target_arr - pos_arr
        forward = forward / (np.linalg.norm(forward) + 1e-8)

        # Calculate right vector (cross product of forward and world up)
        world_up = np.array([0, 0, 1])
        right = np.cross(forward, world_up)
        right_norm = np.linalg.norm(right)

        # Handle case when camera is looking straight down/up
        if right_norm < 0.01:
            world_up = np.array([0, 1, 0])  # Use Y as up instead
            right = np.cross(forward, world_up)
            right_norm = np.linalg.norm(right)

        right = right / (right_norm + 1e-8)

        # Calculate camera up vector
        up = np.cross(right, forward)
        up = up / (np.linalg.norm(up) + 1e-8)

        # MuJoCo xyaxes: x-axis (right) and y-axis (up) of the camera
        xyaxes_str = f"{right[0]:.3f} {right[1]:.3f} {right[2]:.3f} {up[0]:.3f} {up[1]:.3f} {up[2]:.3f}"
        pos_str = " ".join(f"{v:.2f}" for v in pos)

        camera_xml = f'<camera name="{name}" pos="{pos_str}" xyaxes="{xyaxes_str}" fovy="{fovy}"/>'
        self._cameras.append(camera_xml)
        return self

    @property
    def agents(self) -> Dict[str, Agent]:
        """Get dictionary of agents in the scene."""
        return self._agents

    def build(self) -> str:
        """Build the complete MJCF XML for the scene.

        Returns:
            Complete MJCF XML string
        """
        # Ensure lighting is set
        if not self._lighting_xml:
            self._lighting_xml = get_lighting_xml(self.config.lighting_preset)

        # Ensure floor is set
        if not self._floor_xml:
            self.with_floor()

        # Build components
        materials_xml = "\n        ".join(self._materials)
        cameras_xml = "\n        ".join(self._cameras)
        walls_xml = "\n        ".join(self._walls_xml)
        bodies_xml = "\n        ".join(self._bodies)
        actuators_xml = "\n        ".join(self._actuators)
        sensors_xml = "\n        ".join(self._sensors)

        gravity_str = " ".join(f"{v:.3f}" for v in self.config.gravity)

        xml = f'''<mujoco model="aether_scene">
    <option timestep="{self.config.timestep}" gravity="{gravity_str}"/>

    <visual>
        <global offwidth="1920" offheight="1080"/>
        <quality shadowsize="4096"/>
        <rgba haze="0.3 0.5 0.7 1"/>
    </visual>

    <asset>
        {materials_xml}
    </asset>

    <worldbody>
        {self._lighting_xml}

        {cameras_xml}

        {self._floor_xml}

        {walls_xml}

        {bodies_xml}
    </worldbody>

    <actuator>
        {actuators_xml}
    </actuator>

    <sensor>
        {sensors_xml}
    </sensor>
</mujoco>'''

        return xml
