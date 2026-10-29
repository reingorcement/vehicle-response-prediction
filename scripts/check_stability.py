"""Import/prediction/policy/device checks; --native-check explicitly enables a short baseline."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stability_control.runner import main

if __name__ == "__main__":
    main(default_mode="check", allowed_modes=("check", "baseline"))
