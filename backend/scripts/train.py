"""Train on EuroSAT (RGB version): one folder per class, 64x64 JPEG tiles.

    python scripts/train.py --data-dir /path/to/EuroSAT/2750 --limit-per-class 1000
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import landcover  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--limit-per-class", type=int, default=None)
    parser.add_argument("--model-path", type=Path, default=Path(__file__).resolve().parents[1] / "models" / "model.joblib")
    args = parser.parse_args()
    report = landcover.train(args.data_dir, args.model_path, args.limit_per_class)
    print(f"Trained on {report['images']} tiles, classes: {', '.join(report['classes'])}")
    print(f"Cross-validated accuracy: {report['cv_accuracy']:.3f}")
