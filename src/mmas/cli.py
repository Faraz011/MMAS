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


def _bar(value: float, lo: float = 0.0, hi: float = 1.0, width: int = 16) -> str:
    filled = int(round((value - lo) / (hi - lo) * width))
    return "█" * max(0, min(width, filled)) + "░" * max(0, width - filled)


def _mmss(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def _cmd_analyze(args: argparse.Namespace) -> int:
    import json

    from .tool import analyze

    rc = 0
    for audio in args.audio:
        try:
            result = analyze(audio, bundle_path=args.bundle)
        except Exception as e:
            print(f"[ERROR] {audio}: {e}", file=sys.stderr)
            rc = 1
            continue

        s = result.summary
        if args.json:
            print(json.dumps(result.to_json()))
        else:
            print(f"\n  MMAS — {s['file']} ({_mmss(s.get('duration_s', 0))})")
            print("  " + "─" * 52)
            print(f"  Arousal   {s['arousal_mean']:.2f}  {_bar(s['arousal_mean'])}")
            print(f"  Valence   {s['valence_mean']:.2f}  {_bar(s['valence_mean'])}")
            print(f"  Tension   {s['tension_mean']:+.2f}")
            print(f"  Quadrant  {s['emotion_quadrant']}")
            print(f"  Tempo     {s.get('tempo_bpm', '?')} BPM · {s.get('mode', '?')}"
                  f" (major weight {s.get('major_weight', '?')})")
            secs = ", ".join(f"S{int(r.section)} {_mmss(r.start_s)}"
                             for r in result.segments.itertuples())
            print(f"  Sections  {secs}")
            print(f"  Alerts    {s['n_alerts']}")
            for note in result.notes:
                print(f"  • {note}")

        if not args.no_report:
            report = result.save_report(args.out)
            print(f"  Report → {report}")
    return rc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mmas", description="MMAS command line tools")
    parser.add_argument("--workspace", default=".", help="Workspace root path")

    sub = parser.add_subparsers(dest="command", required=True)

    analyze_p = sub.add_parser(
        "analyze",
        help="Analyze audio file(s): emotion trajectory + full song dissection report",
    )
    analyze_p.add_argument("audio", nargs="+", help="Audio file(s): mp3/wav/flac/ogg")
    analyze_p.add_argument("-o", "--out", default="mmas_out", help="Report output directory")
    analyze_p.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    analyze_p.add_argument("--no-report", action="store_true", help="Skip HTML report generation")
    analyze_p.add_argument("--bundle", default=None, help="Path to mmas_tool_bundle.pt")
    analyze_p.set_defaults(func=_cmd_analyze)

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
    # Windows consoles often default to cp1252, which can't render the
    # summary glyphs; degrade gracefully instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
