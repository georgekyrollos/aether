"""Primitive shape objects for Aether environments."""

from dataclasses import dataclass
from typing import Tuple, Optional
from abc import ABC, abstractmethod

from aether.theme.materials import create_colored_material


@dataclass
class PrimitiveBase(ABC):
    """Base class for primitive objects."""

    name: str
    position: Tuple[float, float, float]
    color: str = "gray"
    movable: bool = False
    mass: float = 1.0

    @abstractmethod
    def to_xml(self) -> Tuple[str, str]:
        """Generate MJCF XML for this object.

        Returns:
            Tuple of (body_xml, material_xml)
        """
        raise NotImplementedError

    def _get_common_xml(self) -> Tuple[str, str, str]:
        """Get common XML elements.

        Returns:
            Tuple of (pos_str, joint_xml, mass_attr)
        """
        pos_str = " ".join(f"{v:.3f}" for v in self.position)
        joint_xml = f'<freejoint name="{self.name}_joint"/>' if self.movable else ""
        mass_attr = f'mass="{self.mass}"' if self.movable else ""
        return pos_str, joint_xml, mass_attr


@dataclass
class Box(PrimitiveBase):
    """A box/cube primitive."""

    size: Tuple[float, float, float] = (0.5, 0.5, 0.5)  # Half-sizes

    def to_xml(self) -> Tuple[str, str]:
        """Generate MJCF XML."""
        pos_str, joint_xml, mass_attr = self._get_common_xml()
        size_str = " ".join(f"{v:.3f}" for v in self.size)
        mat_name = f"{self.name}_material"

        material = create_colored_material(mat_name, self.color, "soft")
        material_xml = material.to_xml()

        body_xml = f'''<body name="{self.name}" pos="{pos_str}">
            {joint_xml}
            <geom type="box" size="{size_str}" material="{mat_name}" {mass_attr} contype="1" conaffinity="1"/>
        </body>'''

        return body_xml, material_xml


@dataclass
class Sphere(PrimitiveBase):
    """A sphere primitive."""

    radius: float = 0.3

    def to_xml(self) -> Tuple[str, str]:
        """Generate MJCF XML."""
        pos_str, joint_xml, mass_attr = self._get_common_xml()
        mat_name = f"{self.name}_material"

        material = create_colored_material(mat_name, self.color, "soft")
        material_xml = material.to_xml()

        body_xml = f'''<body name="{self.name}" pos="{pos_str}">
            {joint_xml}
            <geom type="sphere" size="{self.radius:.3f}" material="{mat_name}" {mass_attr} contype="1" conaffinity="1"/>
        </body>'''

        return body_xml, material_xml


@dataclass
class Capsule(PrimitiveBase):
    """A capsule (cylinder with hemispherical ends) primitive."""

    radius: float = 0.3
    length: float = 0.5  # Half-length of the cylindrical part
    euler: Tuple[float, float, float] = (0, 0, 0)  # Rotation in degrees

    def to_xml(self) -> Tuple[str, str]:
        """Generate MJCF XML."""
        pos_str, joint_xml, mass_attr = self._get_common_xml()
        euler_str = " ".join(f"{v:.1f}" for v in self.euler)
        mat_name = f"{self.name}_material"

        material = create_colored_material(mat_name, self.color, "soft")
        material_xml = material.to_xml()

        body_xml = f'''<body name="{self.name}" pos="{pos_str}" euler="{euler_str}">
            {joint_xml}
            <geom type="capsule" size="{self.radius:.3f} {self.length:.3f}" material="{mat_name}" {mass_attr} contype="1" conaffinity="1"/>
        </body>'''

        return body_xml, material_xml


@dataclass
class Cylinder(PrimitiveBase):
    """A cylinder primitive."""

    radius: float = 0.3
    height: float = 0.5  # Half-height
    euler: Tuple[float, float, float] = (0, 0, 0)

    def to_xml(self) -> Tuple[str, str]:
        """Generate MJCF XML."""
        pos_str, joint_xml, mass_attr = self._get_common_xml()
        euler_str = " ".join(f"{v:.1f}" for v in self.euler)
        mat_name = f"{self.name}_material"

        material = create_colored_material(mat_name, self.color, "soft")
        material_xml = material.to_xml()

        body_xml = f'''<body name="{self.name}" pos="{pos_str}" euler="{euler_str}">
            {joint_xml}
            <geom type="cylinder" size="{self.radius:.3f} {self.height:.3f}" material="{mat_name}" {mass_attr} contype="1" conaffinity="1"/>
        </body>'''

        return body_xml, material_xml


def create_box(
    name: str,
    position: Tuple[float, float, float],
    size: float = 0.5,
    color: str = "gold",
    movable: bool = False,
    mass: float = 1.0,
) -> Box:
    """Create a uniform box (cube).

    Args:
        name: Object name
        position: Position (x, y, z)
        size: Half-size (same for all dimensions)
        color: Color name from palette
        movable: Whether the box can move
        mass: Object mass

    Returns:
        Box instance
    """
    return Box(
        name=name,
        position=position,
        size=(size, size, size),
        color=color,
        movable=movable,
        mass=mass,
    )


def create_sphere(
    name: str,
    position: Tuple[float, float, float],
    radius: float = 0.3,
    color: str = "mint",
    movable: bool = False,
    mass: float = 1.0,
) -> Sphere:
    """Create a sphere.

    Args:
        name: Object name
        position: Position (x, y, z)
        radius: Sphere radius
        color: Color name from palette
        movable: Whether the sphere can move
        mass: Object mass

    Returns:
        Sphere instance
    """
    return Sphere(
        name=name,
        position=position,
        radius=radius,
        color=color,
        movable=movable,
        mass=mass,
    )


def create_capsule(
    name: str,
    position: Tuple[float, float, float],
    radius: float = 0.3,
    length: float = 0.5,
    color: str = "teal",
    movable: bool = False,
    mass: float = 1.0,
    euler: Tuple[float, float, float] = (0, 0, 0),
) -> Capsule:
    """Create a capsule.

    Args:
        name: Object name
        position: Position (x, y, z)
        radius: Capsule radius
        length: Half-length of cylindrical part
        color: Color name from palette
        movable: Whether the capsule can move
        mass: Object mass
        euler: Rotation in degrees

    Returns:
        Capsule instance
    """
    return Capsule(
        name=name,
        position=position,
        radius=radius,
        length=length,
        color=color,
        movable=movable,
        mass=mass,
        euler=euler,
    )


def create_cylinder(
    name: str,
    position: Tuple[float, float, float],
    radius: float = 0.3,
    height: float = 0.5,
    color: str = "lavender",
    movable: bool = False,
    mass: float = 1.0,
    euler: Tuple[float, float, float] = (0, 0, 0),
) -> Cylinder:
    """Create a cylinder.

    Args:
        name: Object name
        position: Position (x, y, z)
        radius: Cylinder radius
        height: Half-height
        color: Color name from palette
        movable: Whether the cylinder can move
        mass: Object mass
        euler: Rotation in degrees

    Returns:
        Cylinder instance
    """
    return Cylinder(
        name=name,
        position=position,
        radius=radius,
        height=height,
        color=color,
        movable=movable,
        mass=mass,
        euler=euler,
    )
