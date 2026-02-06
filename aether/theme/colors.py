"""Color palette for Aether environments.

Flat, vibrant colors with no gradients or textures.
Inspired by modern UI design and OpenAI's hide-and-seek aesthetic.
"""

from __future__ import annotations

from typing import Dict, Tuple

# Color definitions as RGB tuples (0-1 range)
COLORS: dict[str, Tuple[float, float, float]] = {
    # Primary agent colors
    "coral": (1.0, 0.4, 0.4),       # Agent type A - warm, energetic
    "teal": (0.2, 0.8, 0.7),        # Agent type B - cool, calm

    # Interactive objects
    "gold": (1.0, 0.8, 0.2),        # Interactive/movable objects
    "amber": (1.0, 0.6, 0.1),       # Alternative interactive color

    # Environment elements
    "slate": (0.4, 0.45, 0.5),      # Obstacles, walls
    "cloud": (0.95, 0.95, 0.97),    # Floor, background
    "midnight": (0.15, 0.15, 0.2),  # Contrast elements

    # Extended palette
    "sky": (0.4, 0.7, 1.0),         # Additional accent
    "mint": (0.4, 0.9, 0.6),        # Success/positive
    "rose": (0.95, 0.5, 0.6),       # Warning/attention
    "lavender": (0.7, 0.6, 0.9),    # Neutral accent
    "sand": (0.95, 0.9, 0.8),       # Warm neutral

    # Grayscale
    "white": (1.0, 1.0, 1.0),
    "light_gray": (0.85, 0.85, 0.85),
    "gray": (0.5, 0.5, 0.5),
    "dark_gray": (0.3, 0.3, 0.3),
    "black": (0.0, 0.0, 0.0),
}


def get_color(name: str) -> Tuple[float, float, float]:
    """Get RGB color tuple by name.

    Args:
        name: Color name from the palette

    Returns:
        RGB tuple with values in 0-1 range

    Raises:
        KeyError: If color name not found
    """
    if name not in COLORS:
        available = ", ".join(sorted(COLORS.keys()))
        raise KeyError(f"Unknown color '{name}'. Available: {available}")
    return COLORS[name]


def get_rgba(name: str, alpha: float = 1.0) -> Tuple[float, float, float, float]:
    """Get RGBA color tuple by name.

    Args:
        name: Color name from the palette
        alpha: Alpha/opacity value (0-1)

    Returns:
        RGBA tuple with values in 0-1 range
    """
    r, g, b = get_color(name)
    return (r, g, b, alpha)


def color_to_string(name: str, alpha: float = 1.0) -> str:
    """Convert color to space-separated string for MJCF XML.

    Args:
        name: Color name from the palette
        alpha: Alpha/opacity value (0-1)

    Returns:
        Space-separated RGBA string (e.g., "1.0 0.4 0.4 1.0")
    """
    rgba = get_rgba(name, alpha)
    return " ".join(f"{v:.3f}" for v in rgba)


def rgb_to_string(rgb: Tuple[float, float, float], alpha: float = 1.0) -> str:
    """Convert RGB tuple to space-separated string for MJCF XML.

    Args:
        rgb: RGB tuple with values in 0-1 range
        alpha: Alpha/opacity value (0-1)

    Returns:
        Space-separated RGBA string
    """
    return " ".join(f"{v:.3f}" for v in (*rgb, alpha))
