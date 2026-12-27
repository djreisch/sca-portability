"""Where data, checkpoints and study outputs live. The two large folders can be moved with environment variables."""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = os.environ.get("SCA_DATA", os.path.join(ROOT, "data"))                       # *.npz trace sets
CKPT = os.environ.get("SCA_CHECKPOINTS", os.path.join(ROOT, "checkpoints"))         # trained models
STUDY = os.path.join(ROOT, "studies", "speck-simon")
RESULTS = os.path.join(STUDY, "results")
PAPER = os.path.join(STUDY, "paper")
