"""Object definitions for Aether environments."""

from aether.objects.primitives import Box, Sphere, Capsule, Cylinder
from aether.objects.obstacles import Wall, Ramp, Platform
from aether.objects.interactables import MovableBox, Button, Door

__all__ = [
    "Box",
    "Sphere",
    "Capsule",
    "Cylinder",
    "Wall",
    "Ramp",
    "Platform",
    "MovableBox",
    "Button",
    "Door",
]
