"""
Import glfw from here, not directly:  from .window import glfw

On macOS, imgui_bundle ships its own copy of the GLFW library, and loading two
copies in one program breaks the window. This points the glfw package at
imgui_bundle's copy, which only works before glfw is first imported.
"""

import importlib.util
import os

_spec = importlib.util.find_spec('imgui_bundle')
if _spec is not None and _spec.origin:
    _lib = os.path.join(os.path.dirname(_spec.origin), 'libglfw.3.dylib')
    if os.path.isfile(_lib):
        os.environ.setdefault('PYGLFW_LIBRARY', _lib)

import glfw  # noqa: E402,F401
