"""Neighborhood Track Builder as a Blender add-on."""

from .blender_binding import operators


def register():
    operators.register()


def unregister():
    operators.unregister()
