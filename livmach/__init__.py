"""LivMach: a simplified, X-ray-scannable digital twin of the human body built from Z-Anatomy."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FBX_DIR = os.path.join(DATA, "z-anatomy", "fbx")
EXTRACT_DIR = os.path.join(DATA, "extracted")
MODEL_DIR = os.path.join(ROOT, "model")
BLENDER = os.environ.get("LIVMACH_BLENDER", os.path.expanduser("~/blender/blender"))
CTSIM_ROOT = os.path.join(ROOT, "ctsim")          # CT simulator (bundled sub-project, python package ctsim/ctsim)
