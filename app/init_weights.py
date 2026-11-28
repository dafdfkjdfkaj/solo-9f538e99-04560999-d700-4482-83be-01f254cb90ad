"""Generate the shared deterministic weight file used by both processes."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from model import init_weights, save_weights

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/data/weights.npz"
    save_weights(out, init_weights())
    print(f"weights written: {out}")
