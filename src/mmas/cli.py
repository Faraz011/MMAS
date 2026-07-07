from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .api import MMAS


def _cmd_check_paths(args: argparse.Namespace) -> int:
    mmas = MMAS(workspace=args.workspace)
    paths = mmas.resolve_deam_paths(deam_root=args.deam_root)

    print(f"Audio dir       : {paths.audio_dir}")
    print(f"Annotations dir : {paths.annotations_dir}")
    print(f"Features dir    : {paths.features_dir}")
    print(f"Arousal CSV     : {paths.arousal_csv}")
    print(f"Valence CSV     : {paths.valence_csv}")
    return 0


def _cmd_scope(args: argparse.Namespace) -> int:
    mmas = MMAS(workspace=args.workspace)
    arousal_df, valence_df, _ = mmas.load_deam_annotations(deam_root=args.deam_root)
    scope = mmas.build_song_scope(arousal_df, valence_df, test_mode=args.test_mode, test_count=args.test_count)

    print(f"Total songs   : {len(scope.all_songs)}")
    print(f"Selected songs: {len(scope.selected_songs)}")
    print(f"Test mode     : {scope.test_mode}")
    return 0


def _cmd_deam_direct_student(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace).resolve()
    pipeline_script = workspace / "run_full_pipeline.py"

    if not pipeline_script.exists():
        print(f"Pipeline script not found: {pipeline_script}")
        return 2

    cmd = [
        sys.executable,
        str(pipeline_script),
        "--deam-only",
        "--direct-student",
        "--student-epochs",
        str(args.student_epochs),
        "--student-temperature",
        str(args.student_temperature),
    ]

    if args.stage:
        cmd.extend(["--stage", args.stage])
    if args.max_songs is not None:
        cmd.extend(["--max-songs", str(args.max_songs)])
    if args.force_rebuild:
        cmd.append("--force-rebuild")
    if args.deam_fused_csv:
        cmd.extend(["--deam-fused-csv", args.deam_fused_csv])
    if args.deam_target_csv:
        cmd.extend(["--deam-target-csv", args.deam_target_csv])

    print("Running:", " ".join(cmd))
    completed = subprocess.run(cmd, cwd=str(workspace), check=False)
    return int(completed.returncode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mmas", description="MMAS command line tools")
    parser.add_argument("--workspace", default=".", help="Workspace root path")

    sub = parser.add_subparsers(dest="command", required=True)

    check_paths = sub.add_parser("check-paths", help="Resolve and print DEAM dataset paths")
    check_paths.add_argument("--deam-root", default="deam_data", help="DEAM root directory")
    check_paths.set_defaults(func=_cmd_check_paths)

    scope = sub.add_parser("scope", help="Print song scope information")
    scope.add_argument("--deam-root", default="deam_data", help="DEAM root directory")
    scope.add_argument("--test-mode", action="store_true", help="Use test mode")
    scope.add_argument("--test-count", type=int, default=10, help="Song count in test mode")
    scope.set_defaults(func=_cmd_scope)

    deam_direct = sub.add_parser(
        "deam-direct-student",
        help="Run DEAM-only pipeline with direct student training (no Teacher1/Teacher2)",
    )
    deam_direct.add_argument(
        "--stage",
        choices=["all", "extract", "train"],
        default="all",
        help="Pipeline stage",
    )
    deam_direct.add_argument("--max-songs", type=int, default=None, help="Limit DEAM songs for quick runs")
    deam_direct.add_argument("--student-epochs", type=int, default=80, help="Student training epochs")
    deam_direct.add_argument("--student-temperature", type=float, default=4.0, help="Student KD temperature")
    deam_direct.add_argument("--force-rebuild", action="store_true", help="Force rebuilding dataset caches")
    deam_direct.add_argument("--deam-fused-csv", default=None, help="Path to pre-extracted DEAM fused CSV")
    deam_direct.add_argument("--deam-target-csv", default=None, help="Path to pre-extracted DEAM target CSV")
    deam_direct.set_defaults(func=_cmd_deam_direct_student)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
