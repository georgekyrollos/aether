"""Programmatic MJCF XML generation for MuJoCo environments."""

from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass, field
import xml.etree.ElementTree as ET
from xml.dom import minidom

from aether.theme.colors import get_color, color_to_string
from aether.theme.materials import Material, create_colored_material
from aether.theme.lighting import get_lighting_xml


@dataclass
class XMLBuilder:
    """Builder for creating MJCF XML documents programmatically."""

    model_name: str = "aether_env"
    timestep: float = 0.002
    gravity: Tuple[float, float, float] = (0, 0, -9.81)

    # Internal storage
    _options: Dict[str, Any] = field(default_factory=dict)
    _assets: List[str] = field(default_factory=list)
    _materials: Dict[str, Material] = field(default_factory=dict)
    _bodies: List[str] = field(default_factory=list)
    _actuators: List[str] = field(default_factory=list)
    _sensors: List[str] = field(default_factory=list)
    _lights_xml: str = ""
    _floor_xml: str = ""
    _cameras: List[str] = field(default_factory=list)

    def set_option(self, key: str, value: Any) -> "XMLBuilder":
        """Set a simulation option.

        Args:
            key: Option name (e.g., 'integrator', 'collision')
            value: Option value

        Returns:
            Self for chaining
        """
        self._options[key] = value
        return self

    def add_material(self, material: Material) -> "XMLBuilder":
        """Add a material definition.

        Args:
            material: Material instance

        Returns:
            Self for chaining
        """
        self._materials[material.name] = material
        return self

    def add_colored_material(
        self, name: str, color: str, style: str = "matte"
    ) -> "XMLBuilder":
        """Add a material with a specific color.

        Args:
            name: Material name
            color: Color name from palette
            style: Style preset ("matte", "soft", "glossy")

        Returns:
            Self for chaining
        """
        material = create_colored_material(name, color, style)
        return self.add_material(material)

    def set_lighting(self, preset: str = "default") -> "XMLBuilder":
        """Set the lighting preset.

        Args:
            preset: Lighting preset name

        Returns:
            Self for chaining
        """
        self._lights_xml = get_lighting_xml(preset)
        return self

    def add_light_xml(self, xml: str) -> "XMLBuilder":
        """Add custom light XML.

        Args:
            xml: Raw MJCF light XML

        Returns:
            Self for chaining
        """
        if self._lights_xml:
            self._lights_xml += "\n        " + xml
        else:
            self._lights_xml = xml
        return self

    def add_floor(
        self,
        size: Tuple[float, float, float] = (20, 20, 0.1),
        pos: Tuple[float, float, float] = (0, 0, 0),
        color: str = "cloud",
        name: str = "floor",
    ) -> "XMLBuilder":
        """Add a floor plane.

        Args:
            size: Floor size (x, y, thickness)
            pos: Floor position
            color: Color name from palette
            name: Floor body name

        Returns:
            Self for chaining
        """
        mat_name = f"{name}_material"
        self.add_colored_material(mat_name, color, "matte")

        size_str = " ".join(f"{v:.3f}" for v in size)
        pos_str = " ".join(f"{v:.3f}" for v in pos)

        self._floor_xml = f'''<body name="{name}" pos="{pos_str}">
            <geom type="box" size="{size_str}" material="{mat_name}" contype="1" conaffinity="1"/>
        </body>'''
        return self

    def add_camera(
        self,
        name: str,
        pos: Tuple[float, float, float],
        target: Tuple[float, float, float] = (0, 0, 0),
        fovy: float = 45,
        mode: str = "fixed",
    ) -> "XMLBuilder":
        """Add a camera.

        Args:
            name: Camera name
            pos: Camera position
            target: Point camera looks at
            fovy: Vertical field of view in degrees
            mode: Camera mode ("fixed", "track", "trackcom")

        Returns:
            Self for chaining
        """
        pos_str = " ".join(f"{v:.2f}" for v in pos)
        target_str = " ".join(f"{v:.2f}" for v in target)

        # Calculate direction from pos to target for xyaxes
        dx = target[0] - pos[0]
        dy = target[1] - pos[1]
        dz = target[2] - pos[2]

        camera_xml = (
            f'<camera name="{name}" pos="{pos_str}" '
            f'mode="{mode}" fovy="{fovy}"/>'
        )
        self._cameras.append(camera_xml)
        return self

    def add_body(self, xml: str) -> "XMLBuilder":
        """Add a body definition.

        Args:
            xml: Raw MJCF body XML

        Returns:
            Self for chaining
        """
        self._bodies.append(xml)
        return self

    def add_box(
        self,
        name: str,
        pos: Tuple[float, float, float],
        size: Tuple[float, float, float],
        color: str = "slate",
        movable: bool = False,
        mass: float = 1.0,
    ) -> "XMLBuilder":
        """Add a box body.

        Args:
            name: Body name
            pos: Position (x, y, z)
            size: Half-sizes (x, y, z)
            color: Color name from palette
            movable: If True, box can move (has freejoint)
            mass: Mass for movable objects

        Returns:
            Self for chaining
        """
        mat_name = f"{name}_material"
        self.add_colored_material(mat_name, color, "soft")

        pos_str = " ".join(f"{v:.3f}" for v in pos)
        size_str = " ".join(f"{v:.3f}" for v in size)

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
        name: str,
        pos: Tuple[float, float, float],
        radius: float,
        color: str = "coral",
        movable: bool = False,
        mass: float = 1.0,
    ) -> "XMLBuilder":
        """Add a sphere body.

        Args:
            name: Body name
            pos: Position (x, y, z)
            radius: Sphere radius
            color: Color name from palette
            movable: If True, sphere can move
            mass: Mass for movable objects

        Returns:
            Self for chaining
        """
        mat_name = f"{name}_material"
        self.add_colored_material(mat_name, color, "soft")

        pos_str = " ".join(f"{v:.3f}" for v in pos)

        joint_xml = f'<freejoint name="{name}_joint"/>' if movable else ""
        mass_attr = f'mass="{mass}"' if movable else ""

        body_xml = f'''<body name="{name}" pos="{pos_str}">
            {joint_xml}
            <geom type="sphere" size="{radius:.3f}" material="{mat_name}" {mass_attr} contype="1" conaffinity="1"/>
        </body>'''

        self._bodies.append(body_xml)
        return self

    def add_capsule(
        self,
        name: str,
        pos: Tuple[float, float, float],
        radius: float,
        length: float,
        color: str = "teal",
        movable: bool = False,
        mass: float = 1.0,
        euler: Tuple[float, float, float] = (0, 0, 0),
    ) -> "XMLBuilder":
        """Add a capsule body.

        Args:
            name: Body name
            pos: Position (x, y, z)
            radius: Capsule radius
            length: Capsule length (half-length for MuJoCo)
            color: Color name from palette
            movable: If True, capsule can move
            mass: Mass for movable objects
            euler: Rotation in degrees (roll, pitch, yaw)

        Returns:
            Self for chaining
        """
        mat_name = f"{name}_material"
        self.add_colored_material(mat_name, color, "soft")

        pos_str = " ".join(f"{v:.3f}" for v in pos)
        euler_str = " ".join(f"{v:.1f}" for v in euler)

        joint_xml = f'<freejoint name="{name}_joint"/>' if movable else ""
        mass_attr = f'mass="{mass}"' if movable else ""

        body_xml = f'''<body name="{name}" pos="{pos_str}" euler="{euler_str}">
            {joint_xml}
            <geom type="capsule" size="{radius:.3f} {length:.3f}" material="{mat_name}" {mass_attr} contype="1" conaffinity="1"/>
        </body>'''

        self._bodies.append(body_xml)
        return self

    def add_cylinder(
        self,
        name: str,
        pos: Tuple[float, float, float],
        radius: float,
        height: float,
        color: str = "gold",
        movable: bool = False,
        mass: float = 1.0,
    ) -> "XMLBuilder":
        """Add a cylinder body.

        Args:
            name: Body name
            pos: Position (x, y, z)
            radius: Cylinder radius
            height: Cylinder height (half-height for MuJoCo)
            color: Color name from palette
            movable: If True, cylinder can move
            mass: Mass for movable objects

        Returns:
            Self for chaining
        """
        mat_name = f"{name}_material"
        self.add_colored_material(mat_name, color, "soft")

        pos_str = " ".join(f"{v:.3f}" for v in pos)

        joint_xml = f'<freejoint name="{name}_joint"/>' if movable else ""
        mass_attr = f'mass="{mass}"' if movable else ""

        body_xml = f'''<body name="{name}" pos="{pos_str}">
            {joint_xml}
            <geom type="cylinder" size="{radius:.3f} {height:.3f}" material="{mat_name}" {mass_attr} contype="1" conaffinity="1"/>
        </body>'''

        self._bodies.append(body_xml)
        return self

    def add_wall(
        self,
        name: str,
        start: Tuple[float, float],
        end: Tuple[float, float],
        height: float = 2.0,
        thickness: float = 0.2,
        color: str = "slate",
    ) -> "XMLBuilder":
        """Add a wall between two points.

        Args:
            name: Wall name
            start: Start point (x, y)
            end: End point (x, y)
            height: Wall height
            thickness: Wall thickness
            color: Color name from palette

        Returns:
            Self for chaining
        """
        import math

        # Calculate wall center and orientation
        cx = (start[0] + end[0]) / 2
        cy = (start[1] + end[1]) / 2
        cz = height / 2

        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.sqrt(dx * dx + dy * dy) / 2
        angle = math.degrees(math.atan2(dy, dx))

        return self.add_box(
            name=name,
            pos=(cx, cy, cz),
            size=(length, thickness / 2, height / 2),
            color=color,
            movable=False,
        )

    def add_actuator(self, xml: str) -> "XMLBuilder":
        """Add an actuator definition.

        Args:
            xml: Raw MJCF actuator XML

        Returns:
            Self for chaining
        """
        self._actuators.append(xml)
        return self

    def add_sensor(self, xml: str) -> "XMLBuilder":
        """Add a sensor definition.

        Args:
            xml: Raw MJCF sensor XML

        Returns:
            Self for chaining
        """
        self._sensors.append(xml)
        return self

    def build(self) -> str:
        """Build the complete MJCF XML document.

        Returns:
            Complete MJCF XML string
        """
        # Build options
        options_str = " ".join(f'{k}="{v}"' for k, v in self._options.items())
        gravity_str = " ".join(f"{v:.3f}" for v in self.gravity)

        # Build materials
        materials_xml = "\n        ".join(m.to_xml() for m in self._materials.values())

        # Build bodies
        bodies_xml = "\n        ".join(self._bodies)

        # Build actuators
        actuators_xml = "\n        ".join(self._actuators) if self._actuators else ""

        # Build sensors
        sensors_xml = "\n        ".join(self._sensors) if self._sensors else ""

        # Build cameras
        cameras_xml = "\n        ".join(self._cameras) if self._cameras else ""

        # Assemble full document
        xml = f'''<mujoco model="{self.model_name}">
    <option timestep="{self.timestep}" gravity="{gravity_str}" {options_str}/>

    <asset>
        {materials_xml}
    </asset>

    <worldbody>
        {self._lights_xml}

        {cameras_xml}

        {self._floor_xml}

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

    def build_pretty(self) -> str:
        """Build the MJCF XML with proper formatting.

        Returns:
            Formatted MJCF XML string
        """
        # Simple cleanup of the XML
        xml = self.build()
        # Remove empty lines and normalize whitespace
        lines = [line for line in xml.split("\n") if line.strip()]
        return "\n".join(lines)
