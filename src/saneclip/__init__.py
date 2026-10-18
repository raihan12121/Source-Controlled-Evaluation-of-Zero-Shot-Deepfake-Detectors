import os

# This machine has an old TensorFlow installed that crashes `transformers`/`diffusers` imports with NumPy 2.
# We never use TensorFlow, so tell transformers to ignore it. Must be set before those libraries are imported.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
