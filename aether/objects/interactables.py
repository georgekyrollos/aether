"""Interactable objects for Aether environments."""

from dataclasses import dataclass
from typing import Tuple, Optional

from aether.theme.materials import create_colored_material


@dataclass
class MovableBox:
    """A box that can be pushed/moved by agents."""

    name: str
    position: Tuple[float, float, float]
    size: float = 0.5  # Half-size (uniform)
    mass: float = 5.0
    color: str = "gold"
    friction: Tuple[float, float, float] = (0.8, 0.005, 0.0001)

    def to_xml(self) -> Tuple[str, str]:
        """Generate MJCF XML.

        Returns:
            Tuple of (body_xml, material_xml)
        """
        pos_str = " ".join(f"{v:.3f}" for v in self.position)
        size_str = f"{self.size:.3f} {self.size:.3f} {self.size:.3f}"
        friction_str = " ".join(f"{v}" for v in self.friction)
        mat_name = f"{self.name}_material"

        material = create_colored_material(mat_name, self.color, "soft")
        material_xml = material.to_xml()

        body_xml = f'''<body name="{self.name}" pos="{pos_str}">
            <freejoint name="{self.name}_joint"/>
            <geom type="box" size="{size_str}" material="{mat_name}" mass="{self.mass}" friction="{friction_str}" contype="1" conaffinity="1"/>
        </body>'''

        return body_xml, material_xml


@dataclass
class Button:
    """A pressable button that can trigger events.

    The button is a small cylinder that can be pressed down.
    Contact detection is done via sensors.
    """

    name: str
    position: Tuple[float, float, float]
    radius: float = 0.3
    height: float = 0.1
    color: str = "coral"
    pressed_color: str = "rose"

    def to_xml(self) -> Tuple[str, str, str]:
        """Generate MJCF XML.

        Returns:
            Tuple of (body_xml, material_xml, sensor_xml)
        """
        pos_str = " ".join(f"{v:.3f}" for v in self.position)
        mat_name = f"{self.name}_material"

        material = create_colored_material(mat_name, self.color, "soft")
        material_xml = material.to_xml()

        body_xml = f'''<body name="{self.name}" pos="{pos_str}">
            <geom name="{self.name}_geom" type="cylinder" size="{self.radius:.3f} {self.height:.3f}" material="{mat_name}" contype="1" conaffinity="1"/>
        </body>'''

        # Touch sensor for detecting button press
        sensor_xml = f'<touch name="{self.name}_touch" site="{self.name}_site"/>'

        return body_xml, material_xml, sensor_xml


@dataclass
class Door:
    """A door that can be opened/closed.

    The door rotates around a hinge joint.
    """

    name: str
    position: Tuple[float, float, float]  # Hinge position
    width: float = 1.5
    height: float = 2.0
    thickness: float = 0.1
    color: str = "amber"
    initial_angle: float = 0  # Degrees
    hinge_side: str = "left"  # "left" or "right"

    def to_xml(self) -> Tuple[str, str, str]:
        """Generate MJCF XML.

        Returns:
            Tuple of (body_xml, material_xml, actuator_xml)
        """
        pos_str = " ".join(f"{v:.3f}" for v in self.position)
        mat_name = f"{self.name}_material"

        material = create_colored_material(mat_name, self.color, "soft")
        material_xml = material.to_xml()

        # Door panel offset from hinge
        if self.hinge_side == "left":
            panel_offset = self.width / 2
        else:
            panel_offset = -self.width / 2

        body_xml = f'''<body name="{self.name}" pos="{pos_str}">
            <joint name="{self.name}_hinge" type="hinge" axis="0 0 1" range="-90 90" damping="5"/>
            <geom type="box" size="{self.width/2:.3f} {self.thickness/2:.3f} {self.height/2:.3f}" pos="{panel_offset:.3f} 0 0" material="{mat_name}" contype="1" conaffinity="1"/>
        </body>'''

        # Position actuator for door control
        actuator_xml = f'<position name="{self.name}_actuator" joint="{self.name}_hinge" kp="100"/>'

        return body_xml, material_xml, actuator_xml


@dataclass
class Lever:
    """A lever that can be pulled to trigger events."""

    name: str
    position: Tuple[float, float, float]
    length: float = 0.5
    radius: float = 0.05
    color: str = "slate"
    handle_color: str = "coral"

    def to_xml(self) -> Tuple[str, str, str]:
        """Generate MJCF XML.

        Returns:
            Tuple of (body_xml, material_xml, sensor_xml)
        """
        pos_str = " ".join(f"{v:.3f}" for v in self.position)
        mat_name = f"{self.name}_material"
        handle_mat_name = f"{self.name}_handle_material"

        material = create_colored_material(mat_name, self.color, "matte")
        handle_material = create_colored_material(handle_mat_name, self.handle_color, "soft")
        material_xml = material.to_xml() + "\n        " + handle_material.to_xml()

        body_xml = f'''<body name="{self.name}" pos="{pos_str}">
            <joint name="{self.name}_joint" type="hinge" axis="1 0 0" range="-45 45" damping="2"/>
            <geom type="capsule" size="{self.radius:.3f} {self.length/2:.3f}" material="{mat_name}" contype="1" conaffinity="1"/>
            <geom type="sphere" size="{self.radius*2:.3f}" pos="0 0 {self.length:.3f}" material="{handle_mat_name}" contype="1" conaffinity="1"/>
        </body>'''

        # Joint position sensor
        sensor_xml = f'<jointpos name="{self.name}_pos" joint="{self.name}_joint"/>'

        return body_xml, material_xml, sensor_xml


def create_movable_box(
    name: str,
    position: Tuple[float, float, float],
    size: float = 0.5,
    mass: float = 5.0,
    color: str = "gold",
) -> MovableBox:
    """Create a movable box.

    Args:
        name: Box name
        position: Position (x, y, z)
        size: Box half-size (uniform)
        mass: Box mass
        color: Color name from palette

    Returns:
        MovableBox instance
    """
    return MovableBox(
        name=name,
        position=position,
        size=size,
        mass=mass,
        color=color,
    )


def create_button(
    name: str,
    position: Tuple[float, float, float],
    radius: float = 0.3,
    color: str = "coral",
) -> Button:
    """Create a button.

    Args:
        name: Button name
        position: Position (x, y, z)
        radius: Button radius
        color: Color name from palette

    Returns:
        Button instance
    """
    return Button(
        name=name,
        position=position,
        radius=radius,
        color=color,
    )


def create_door(
    name: str,
    position: Tuple[float, float, float],
    width: float = 1.5,
    height: float = 2.0,
    color: str = "amber",
    hinge_side: str = "left",
) -> Door:
    """Create a door.

    Args:
        name: Door name
        position: Hinge position (x, y, z)
        width: Door width
        height: Door height
        color: Color name from palette
        hinge_side: "left" or "right"

    Returns:
        Door instance
    """
    return Door(
        name=name,
        position=position,
        width=width,
        height=height,
        color=color,
        hinge_side=hinge_side,
    )


def create_lever(
    name: str,
    position: Tuple[float, float, float],
    length: float = 0.5,
    color: str = "slate",
    handle_color: str = "coral",
) -> Lever:
    """Create a lever.

    Args:
        name: Lever name
        position: Base position (x, y, z)
        length: Lever length
        color: Lever shaft color
        handle_color: Handle color

    Returns:
        Lever instance
    """
    return Lever(
        name=name,
        position=position,
        length=length,
        color=color,
        handle_color=handle_color,
    )
