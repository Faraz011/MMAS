from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def _run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def install_dependencies(mmas_version: str, use_testpypi: bool) -> None:
    pip_cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"]
    _run(pip_cmd)

    if use_testpypi:
        mmas_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--index-url",
            "https://test.pypi.org/simple/",
            "--extra-index-url",
            "https://pypi.org/simple",
            f"mmas=={mmas_version}",
        ]
    else:
        mmas_cmd = [sys.executable, "-m", "pip", "install", f"mmas=={mmas_version}"]

    _run(mmas_cmd)

    audio_cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "torch",
        "transformers",
        "librosa",
        "soundfile",
        "basic-pitch",
        "pretty_midi",
        "mido",
    ]
    _run(audio_cmd)


def _safe_stats(array_like) -> dict:
    arr = np.asarray(array_like, dtype=float)
    if arr.size == 0:
        return {
            "size": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
        }

    return {
        "size": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def run_analysis(audio_path: Path, output_json: Path) -> None:
    from mmas.features.acoustic.mert import load_acoustic_mert
    from mmas import MMAS

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    mert_df = load_acoustic_mert(str(audio_path))
    note_density = MMAS.extract_note_density(str(audio_path))

    result = {
        "audio_path": str(audio_path),
        "mert": {
            "ok": mert_df is not None,
            "shape": list(mert_df.shape) if mert_df is not None else [0, 0],
            "columns": mert_df.columns.tolist() if mert_df is not None else [],
            "stats": _safe_stats(mert_df.values if mert_df is not None else []),
        },
        "note_density": {
            "ok": note_density is not None,
            "stats": _safe_stats(note_density if note_density is not None else []),
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("[OK] Analysis complete")
    print(f"[OK] Output JSON: {output_json}")
    print(f"[INFO] MERT shape: {result['mert']['shape']}")
    print(f"[INFO] Note density size: {result['note_density']['stats']['size']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MMAS audio test in Google Colab")
    parser.add_argument("--audio", required=True, help="Path to audio file, e.g. /content/song.mp3")
    parser.add_argument("--output", default="/content/mmas_result.json", help="Output JSON path")
    parser.add_argument("--mmas-version", default="0.1.0", help="MMAS package version")
    parser.add_argument("--use-testpypi", action="store_true", help="Install MMAS from TestPyPI")
    parser.add_argument("--skip-install", action="store_true", help="Skip pip installs and run analysis directly")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    audio_path = Path(args.audio)
    output_json = Path(args.output)

    if not args.skip_install:
        install_dependencies(mmas_version=args.mmas_version, use_testpypi=args.use_testpypi)

    run_analysis(audio_path=audio_path, output_json=output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
