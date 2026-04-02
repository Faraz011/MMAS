from __future__ import annotations

import argparse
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

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
