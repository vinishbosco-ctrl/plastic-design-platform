#!/usr/bin/env python3
"""
run.py — PolyMind Launcher
--------------------------
Trains models if needed, then starts the Flask development server.

Usage:
    python run.py
    python run.py --port 8080
    python run.py --retrain      # force re-train even if models exist
"""

import argparse
import subprocess
import sys
from pathlib import Path

BASE   = Path(__file__).parent
MODELS = BASE / "models" / "metadata.json"
DATA   = BASE / "data" / "plastics_dataset.csv"


def models_are_compatible():
    """Return False if the saved .pkl files can't be loaded on this Python/sklearn."""
    try:
        import joblib
        pkls = list((BASE / "models").glob("model_*.pkl"))
        if not pkls:
            return False
        joblib.load(pkls[0])   # probe one file
        return True
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="PolyMind launcher")
    parser.add_argument("--port",    type=int, default=5050)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    # 1. Generate dataset if missing
    if not DATA.exists() or args.retrain:
        print("📊 Generating dataset…")
        subprocess.run([sys.executable, str(BASE / "data" / "generate_dataset.py")], check=True)

    # 2. Train models if missing OR incompatible with current Python/sklearn version
    need_train = not MODELS.exists() or args.retrain
    if not need_train and not models_are_compatible():
        print("⚠️  Pre-built models are incompatible with your Python/scikit-learn version.")
        print("   Re-training now — this takes about 60 seconds…\n")
        need_train = True

    if need_train:
        print("🔬 Training models…")
        subprocess.run([sys.executable, str(BASE / "models" / "train_models.py")], check=True)
    else:
        print("✅ Models already trained. Use --retrain to rebuild.")

    # 3. Start Flask
    print(f"\n🚀 Starting PolyMind on http://localhost:{args.port}\n")
    from app import app
    app.run(debug=False, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
