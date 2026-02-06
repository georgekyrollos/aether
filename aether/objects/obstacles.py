"""Static obstacle objects for Aether environments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import math

from aether.theme.materials import create_colored_material


@dataclass
class Wall:
    """A wall segment between two points."""

    name: str
    start: Tuple[float, float]  # Start point (x, y)
    end: Tuple[float, float]  # End point (x, y)
    height: float = 2.0
    thickness: float = 0.2
    color: str = "slate"

    def to_xml(self) -> Tuple[str, str]:
        """Generate MJCF XML.

        Returns:
            Tuple of (body_xml, material_xml)
        """
        # Calculate wall center and orientation
        cx = (self.start[0] + self.end[0]) / 2
        cy = (self.start[1] + self.end[1]) / 2
        cz = self.height / 2

        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        length = math.sqrt(dx * dx + dy * dy) / 2
        angle = math.degrees(math.atan2(dy, dx))

        pos_str = f"{cx:.3f} {cy:.3f} {cz:.3f}"
        euler_str = f"0 0 {angle:.1f}"
        size_str = f"{length:.3f} {self.thickness/2:.3f} {self.height/2:.3f}"
        mat_name = f"{self.name}_material"

        material = create_colored_material(mat_name, self.color, "matte")
        material_xml = material.to_xml()

        body_xml = f'''<body name="{self.name}" pos="{pos_str}" euler="{euler_str}">
            <geom type="box" size="{size_str}" material="{mat_name}" contype="1" conaffinity="1"/>
        </body>'''

        return body_xml, material_xml


@dataclass
class Ramp:
    """An inclined ramp surface."""

    name: str
    position: Tuple[float, float, float]  # Base position
    length: float = 2.0
    width: float = 1.0
    height: float = 0.5  # Height at top
    angle: float = 0  # Rotation around z-axis in degrees
    color: str = "slate"

    def to_xml(self) -> Tuple[str, str]:
        """Generate MJCF XML."""
        # Calculate ramp geometry
        slope_angle = math.degrees(math.atan2(self.height, self.length))
        slope_length = math.sqrt(self.length**2 + self.height**2) / 2
        thickness = 0.05

        # Position at center of ramp
        cx = self.position[0] + self.length / 2 * math.cos(math.radians(self.angle))
        cy = self.position[1] + self.length / 2 * math.sin(math.radians(self.angle))
        cz = self.position[2] + self.height / 2

        pos_str = f"{cx:.3f} {cy:.3f} {cz:.3f}"
        euler_str = f"0 {-slope_angle:.1f} {self.angle:.1f}"
        size_str = f"{slope_length:.3f} {self.width/2:.3f} {thickness:.3f}"
        mat_name = f"{self.name}_material"

        material = create_colored_material(mat_name, self.color, "matte")
        material_xml = material.to_xml()

        body_xml = f'''<body name="{self.name}" pos="{pos_str}" euler="{euler_str}">
            <geom type="box" size="{size_str}" material="{mat_name}" contype="1" conaffinity="1"/>
        </body>'''

        return body_xml, material_xml


@dataclass
class Platform:
    """A raised platform surface."""

    name: str
    position: Tuple[float, float, float]  # Center position
    size: Tuple[float, float] = (2.0, 2.0)  # Width, depth
    thickness: float = 0.1
    color: str = "slate"

    def to_xml(self) -> Tuple[str, str]:
        """Generate MJCF XML."""
        pos_str = " ".join(f"{v:.3f}" for v in self.position)
        size_str = f"{self.size[0]/2:.3f} {self.size[1]/2:.3f} {self.thickness:.3f}"
        mat_name = f"{self.name}_material"

        material = create_colored_material(mat_name, self.color, "matte")
        material_xml = material.to_xml()

        body_xml = f'''<body name="{self.name}" pos="{pos_str}">
            <geom type="box" size="{size_str}" material="{mat_name}" contype="1" conaffinity="1"/>
        </body>'''

        return body_xml, material_xml


@dataclass
class Pillar:
    """A vertical pillar/column."""

    name: str
    position: Tuple[float, float, float]  # Base center position
    radius: float = 0.3
    height: float = 2.0
    color: str = "slate"

    def to_xml(self) -> Tuple[str, str]:
        """Generate MJCF XML."""
        # Position at vertical center
        cx, cy, cz = self.position
        cz = cz + self.height / 2

        pos_str = f"{cx:.3f} {cy:.3f} {cz:.3f}"
        mat_name = f"{self.name}_material"

        material = create_colored_material(mat_name, self.color, "matte")
        material_xml = material.to_xml()

        body_xml = f'''<body name="{self.name}" pos="{pos_str}">
            <geom type="cylinder" size="{self.radius:.3f} {self.height/2:.3f}" material="{mat_name}" contype="1" conaffinity="1"/>
        </body>'''

        return body_xml, material_xml


def create_wall(
    name: str,
    start: Tuple[float, float],
    end: Tuple[float, float],
    height: float = 2.0,
    thickness: float = 0.2,
    color: str = "slate",
) -> Wall:
    """Create a wall segment.

    Args:
        name: Wall name
        start: Start point (x, y)
        end: End point (x, y)
        height: Wall height
        thickness: Wall thickness
        color: Color name from palette

    Returns:
        Wall instance
    """
    return Wall(
        name=name,
        start=start,
        end=end,
        height=height,
        thickness=thickness,
        color=color,
    )


def create_boundary_walls(
    size: float,
    height: float = 2.0,
    thickness: float = 0.2,
    color: str = "slate",
) -> list[Wall]:
    """Create boundary walls around a square area.

    Args:
        size: Half-size of the bounded area
        height: Wall height
        thickness: Wall thickness
        color: Color name from palette

    Returns:
        List of four Wall instances
    """
    return [
        Wall("wall_north", (-size, size), (size, size), height, thickness, color),
        Wall("wall_south", (-size, -size), (size, -size), height, thickness, color),
        Wall("wall_east", (size, -size), (size, size), height, thickness, color),
        Wall("wall_west", (-size, -size), (-size, size), height, thickness, color),
    ]


def create_ramp(
    name: str,
    position: Tuple[float, float, float],
    length: float = 2.0,
    width: float = 1.0,
    height: float = 0.5,
    angle: float = 0,
    color: str = "slate",
) -> Ramp:
    """Create a ramp.

    Args:
        name: Ramp name
        position: Base position (x, y, z)
        length: Ramp length
        width: Ramp width
        height: Height at top
        angle: Rotation around z-axis in degrees
        color: Color name from palette

    Returns:
        Ramp instance
    """
    return Ramp(
        name=name,
        position=position,
        length=length,
        width=width,
        height=height,
        angle=angle,
        color=color,
    )


def create_platform(
    name: str,
    position: Tuple[float, float, float],
    size: Tuple[float, float] = (2.0, 2.0),
    thickness: float = 0.1,
    color: str = "slate",
) -> Platform:
    """Create a platform.

    Args:
        name: Platform name
        position: Center position (x, y, z)
        size: Platform size (width, depth)
        thickness: Platform thickness
        color: Color name from palette

    Returns:
        Platform instance
    """
    return Platform(
        name=name,
        position=position,
        size=size,
        thickness=thickness,
        color=color,
    )


def create_pillar(
    name: str,
    position: Tuple[float, float, float],
    radius: float = 0.3,
    height: float = 2.0,
    color: str = "slate",
) -> Pillar:
    """Create a pillar.

    Args:
        name: Pillar name
        position: Base position (x, y, z)
        radius: Pillar radius
        height: Pillar height
        color: Color name from palette

    Returns:
        Pillar instance
    """
    return Pillar(
        name=name,
        position=position,
        radius=radius,
        height=height,
        color=color,
    )
