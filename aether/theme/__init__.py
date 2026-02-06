"""Visual theme system for Aether environments."""

from aether.theme.colors import COLORS, get_color, get_rgba
from aether.theme.materials import MATERIALS, get_material_xml
from aether.theme.lighting import LIGHTING_PRESETS, get_lighting_xml

__all__ = [
    "COLORS",
    "get_color",
    "get_rgba",
    "MATERIALS",
    "get_material_xml",
    "LIGHTING_PRESETS",
    "get_lighting_xml",
]
