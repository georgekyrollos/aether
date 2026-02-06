"""MuJoCo material definitions for Aether's clean visual style.

Materials are configured for a flat, matte appearance with minimal
specular highlights and no reflections.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from aether.theme.colors import get_color, color_to_string


@dataclass
class Material:
    """MuJoCo material definition."""

    name: str
    color: str  # Color name from palette
    specular: float = 0.1  # Low specular for matte look
    shininess: float = 0.1  # Low shininess for soft appearance
    reflectance: float = 0.0  # No mirror effects
    emission: float = 0.0  # No self-illumination
    alpha: float = 1.0  # Full opacity by default

    def to_xml(self) -> str:
        """Generate MJCF XML for this material."""
        rgba = color_to_string(self.color, self.alpha)
        return (
            f'<material name="{self.name}" '
            f'rgba="{rgba}" '
            f'specular="{self.specular:.2f}" '
            f'shininess="{self.shininess:.2f}" '
            f'reflectance="{self.reflectance:.2f}" '
            f'emission="{self.emission:.2f}"/>'
        )


# Predefined materials for common use cases
MATERIALS: dict[str, Material] = {
    # Flat matte - default for most objects
    "flat_matte": Material(
        name="flat_matte",
        color="gray",
        specular=0.1,
        shininess=0.1,
        reflectance=0.0,
    ),
    # Floor material - very subtle sheen
    "floor": Material(
        name="floor",
        color="cloud",
        specular=0.05,
        shininess=0.05,
        reflectance=0.0,
    ),
    # Wall material - slightly more defined
    "wall": Material(
        name="wall",
        color="slate",
        specular=0.15,
        shininess=0.1,
        reflectance=0.0,
    ),
    # Agent material - slightly glossy for visibility
    "agent": Material(
        name="agent",
        color="coral",
        specular=0.2,
        shininess=0.2,
        reflectance=0.0,
    ),
    # Interactive object - subtle highlight
    "interactive": Material(
        name="interactive",
        color="gold",
        specular=0.25,
        shininess=0.15,
        reflectance=0.0,
    ),
    # Transparent material for glass-like objects
    "glass": Material(
        name="glass",
        color="sky",
        specular=0.4,
        shininess=0.6,
        reflectance=0.1,
        alpha=0.3,
    ),
}


def get_material(name: str) -> Material:
    """Get a predefined material by name.

    Args:
        name: Material name

    Returns:
        Material instance

    Raises:
        KeyError: If material not found
    """
    if name not in MATERIALS:
        available = ", ".join(sorted(MATERIALS.keys()))
        raise KeyError(f"Unknown material '{name}'. Available: {available}")
    return MATERIALS[name]


def get_material_xml(name: str) -> str:
    """Get MJCF XML for a predefined material.

    Args:
        name: Material name

    Returns:
        MJCF XML string for the material
    """
    return get_material(name).to_xml()


def create_material(
    name: str,
    color: str,
    specular: float = 0.1,
    shininess: float = 0.1,
    reflectance: float = 0.0,
    emission: float = 0.0,
    alpha: float = 1.0,
) -> Material:
    """Create a custom material with the given properties.

    Args:
        name: Unique material name
        color: Color name from the palette
        specular: Specular reflection (0-1)
        shininess: Surface shininess (0-1)
        reflectance: Mirror reflectance (0-1)
        emission: Self-illumination (0-1)
        alpha: Opacity (0-1)

    Returns:
        New Material instance
    """
    return Material(
        name=name,
        color=color,
        specular=specular,
        shininess=shininess,
        reflectance=reflectance,
        emission=emission,
        alpha=alpha,
    )


def create_colored_material(name: str, color: str, style: str = "matte") -> Material:
    """Create a material with a specific color and style preset.

    Args:
        name: Unique material name
        color: Color name from the palette
        style: One of "matte", "soft", "glossy"

    Returns:
        New Material instance
    """
    style_presets = {
        "matte": {"specular": 0.1, "shininess": 0.1},
        "soft": {"specular": 0.15, "shininess": 0.15},
        "glossy": {"specular": 0.3, "shininess": 0.3},
    }

    if style not in style_presets:
        style = "matte"

    return Material(name=name, color=color, **style_presets[style])
