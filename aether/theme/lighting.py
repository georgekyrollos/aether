"""Lighting presets for Aether environments.

Soft, even illumination designed to minimize harsh shadows
while maintaining depth and visual clarity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Light:
    """MuJoCo light definition."""

    name: str
    pos: Tuple[float, float, float]  # Position
    dir: Tuple[float, float, float] = (0, 0, -1)  # Direction
    diffuse: Tuple[float, float, float] = (0.8, 0.8, 0.8)
    ambient: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    specular: Tuple[float, float, float] = (0.3, 0.3, 0.3)
    directional: bool = True
    castshadow: bool = True
    active: bool = True

    def to_xml(self) -> str:
        """Generate MJCF XML for this light."""
        pos_str = " ".join(f"{v:.2f}" for v in self.pos)
        dir_str = " ".join(f"{v:.2f}" for v in self.dir)
        diffuse_str = " ".join(f"{v:.2f}" for v in self.diffuse)
        ambient_str = " ".join(f"{v:.2f}" for v in self.ambient)
        specular_str = " ".join(f"{v:.2f}" for v in self.specular)

        return (
            f'<light name="{self.name}" '
            f'pos="{pos_str}" '
            f'dir="{dir_str}" '
            f'diffuse="{diffuse_str}" '
            f'ambient="{ambient_str}" '
            f'specular="{specular_str}" '
            f'directional="{str(self.directional).lower()}" '
            f'castshadow="{str(self.castshadow).lower()}" '
            f'active="{str(self.active).lower()}"/>'
        )


@dataclass
class LightingPreset:
    """A complete lighting setup with multiple lights."""

    name: str
    lights: List[Light]
    description: str = ""

    def to_xml(self) -> str:
        """Generate MJCF XML for all lights in this preset."""
        return "\n        ".join(light.to_xml() for light in self.lights)


# Predefined lighting presets
LIGHTING_PRESETS: dict[str, LightingPreset] = {
    # Default soft lighting - good for most scenarios
    "default": LightingPreset(
        name="default",
        description="Soft, even lighting with minimal shadows",
        lights=[
            # Main overhead light
            Light(
                name="main",
                pos=(0, 0, 15),
                dir=(0, 0, -1),
                diffuse=(0.7, 0.7, 0.7),
                ambient=(0.3, 0.3, 0.3),
                specular=(0.2, 0.2, 0.2),
                castshadow=True,
            ),
            # Fill light from side (slightly warm)
            Light(
                name="fill_1",
                pos=(10, 10, 10),
                dir=(-0.5, -0.5, -0.7),
                diffuse=(0.25, 0.24, 0.22),
                ambient=(0.0, 0.0, 0.0),
                specular=(0.1, 0.1, 0.1),
                castshadow=False,
            ),
            # Counter fill (slightly cool)
            Light(
                name="fill_2",
                pos=(-10, -10, 8),
                dir=(0.5, 0.5, -0.7),
                diffuse=(0.2, 0.22, 0.25),
                ambient=(0.0, 0.0, 0.0),
                specular=(0.1, 0.1, 0.1),
                castshadow=False,
            ),
        ],
    ),
    # Bright, flat lighting for clear visibility
    "studio": LightingPreset(
        name="studio",
        description="Bright, flat lighting with no shadows",
        lights=[
            Light(
                name="key",
                pos=(0, 0, 20),
                dir=(0, 0, -1),
                diffuse=(0.8, 0.8, 0.8),
                ambient=(0.4, 0.4, 0.4),
                specular=(0.1, 0.1, 0.1),
                castshadow=False,
            ),
            Light(
                name="fill",
                pos=(5, 5, 15),
                dir=(-0.3, -0.3, -0.9),
                diffuse=(0.4, 0.4, 0.4),
                ambient=(0.0, 0.0, 0.0),
                specular=(0.05, 0.05, 0.05),
                castshadow=False,
            ),
        ],
    ),
    # Dramatic lighting with stronger shadows
    "dramatic": LightingPreset(
        name="dramatic",
        description="High contrast lighting with defined shadows",
        lights=[
            Light(
                name="key",
                pos=(5, 5, 12),
                dir=(-0.4, -0.4, -0.8),
                diffuse=(0.9, 0.85, 0.8),
                ambient=(0.15, 0.15, 0.18),
                specular=(0.3, 0.3, 0.3),
                castshadow=True,
            ),
            Light(
                name="rim",
                pos=(-8, -8, 6),
                dir=(0.5, 0.5, -0.7),
                diffuse=(0.2, 0.25, 0.3),
                ambient=(0.0, 0.0, 0.0),
                specular=(0.2, 0.2, 0.2),
                castshadow=False,
            ),
        ],
    ),
    # Outdoor-style lighting
    "outdoor": LightingPreset(
        name="outdoor",
        description="Natural outdoor lighting simulation",
        lights=[
            # Sun
            Light(
                name="sun",
                pos=(20, 10, 30),
                dir=(-0.5, -0.25, -0.83),
                diffuse=(1.0, 0.95, 0.85),
                ambient=(0.35, 0.38, 0.45),
                specular=(0.4, 0.4, 0.4),
                directional=True,
                castshadow=True,
            ),
            # Sky fill
            Light(
                name="sky",
                pos=(0, 0, 25),
                dir=(0, 0, -1),
                diffuse=(0.15, 0.18, 0.25),
                ambient=(0.0, 0.0, 0.0),
                specular=(0.0, 0.0, 0.0),
                castshadow=False,
            ),
        ],
    ),
}


def get_lighting_preset(name: str) -> LightingPreset:
    """Get a lighting preset by name.

    Args:
        name: Preset name

    Returns:
        LightingPreset instance

    Raises:
        KeyError: If preset not found
    """
    if name not in LIGHTING_PRESETS:
        available = ", ".join(sorted(LIGHTING_PRESETS.keys()))
        raise KeyError(f"Unknown lighting preset '{name}'. Available: {available}")
    return LIGHTING_PRESETS[name]


def get_lighting_xml(name: str = "default") -> str:
    """Get MJCF XML for a lighting preset.

    Args:
        name: Preset name (default: "default")

    Returns:
        MJCF XML string for all lights in the preset
    """
    return get_lighting_preset(name).to_xml()


def create_simple_lighting(
    brightness: float = 0.8,
    ambient: float = 0.3,
    height: float = 15,
) -> str:
    """Create a simple single-light setup.

    Args:
        brightness: Main light diffuse intensity
        ambient: Ambient light level
        height: Light height above scene

    Returns:
        MJCF XML for a simple light
    """
    light = Light(
        name="main",
        pos=(0, 0, height),
        dir=(0, 0, -1),
        diffuse=(brightness, brightness, brightness),
        ambient=(ambient, ambient, ambient),
        specular=(0.2, 0.2, 0.2),
    )
    return light.to_xml()
