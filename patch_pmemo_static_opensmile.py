from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mmas.features.acoustic.opensmile import ACOUSTIC_FEATURE_MAP


def build_static_source_map(static_df: pd.DataFrame) -> dict[str, str | None]:
    cols = set(static_df.columns)
    source_map: dict[str, str | None] = {}

    for _, (amean_col, stddev_col) in ACOUSTIC_FEATURE_MAP.items():
        a_src = amean_col if amean_col in cols else None
        s_src = stddev_col if stddev_col in cols else None

        if a_src is None and "pcm_fftmag_mfcc_" in amean_col:
            alt = amean_col.replace("pcm_fftmag_", "")
            if alt in cols:
                a_src = alt

        if s_src is None and "pcm_fftmag_mfcc_" in stddev_col:
            alt = stddev_col.replace("pcm_fftmag_", "")
            if alt in cols:
                s_src = alt

        source_map[amean_col] = a_src
        source_map[stddev_col] = s_src

    return source_map


def patch_pmemo_fused_with_static(
    pmemo_fused_csv: Path,
    static_features_csv: Path,
    output_csv: Path,
) -> dict:
    pmemo_df = pd.read_csv(pmemo_fused_csv)
    static_df = pd.read_csv(static_features_csv)

    pmemo_df.columns = [c.strip() for c in pmemo_df.columns]
    static_df.columns = [c.strip().lower() for c in static_df.columns]

    if "Song_ID" not in pmemo_df.columns:
        raise ValueError("pmemo fused CSV must contain Song_ID column")
    if "musicid" not in static_df.columns:
        raise ValueError("static_features.csv must contain musicId column")

    static_sources = build_static_source_map(static_df)
    static_indexed = static_df.set_index("musicid")

    patched_cols = 0
    missing_in_static = []

    for feature_name, (amean_col, stddev_col) in ACOUSTIC_FEATURE_MAP.items():
        target_amean = feature_name
        target_std = f"{feature_name}_Std"

        if target_amean not in pmemo_df.columns:
            pmemo_df[target_amean] = 0.0
        if target_std not in pmemo_df.columns:
            pmemo_df[target_std] = 0.0

        amean_src = static_sources.get(amean_col)
        std_src = static_sources.get(stddev_col)

        if amean_src is None:
            missing_in_static.append(amean_col)
        if std_src is None:
            missing_in_static.append(stddev_col)

        amean_all_zero = (pd.to_numeric(pmemo_df[target_amean], errors="coerce").fillna(0.0) == 0.0).all()
        std_all_zero = (pd.to_numeric(pmemo_df[target_std], errors="coerce").fillna(0.0) == 0.0).all()

        if amean_src is not None and amean_all_zero:
            mapping = static_indexed[amean_src].to_dict()
            pmemo_df[target_amean] = pmemo_df["Song_ID"].map(mapping).fillna(0.0)
            patched_cols += 1

        if std_src is not None and std_all_zero:
            mapping = static_indexed[std_src].to_dict()
            pmemo_df[target_std] = pmemo_df["Song_ID"].map(mapping).fillna(0.0)
            patched_cols += 1

    if "frametime" not in pmemo_df.columns:
        pmemo_df["frametime"] = 0.0

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pmemo_df.to_csv(output_csv, index=False)

    zero_cols_after = [
        c for c in pmemo_df.select_dtypes(include="number").columns
        if (pd.to_numeric(pmemo_df[c], errors="coerce").fillna(0.0) == 0.0).all()
    ]

    return {
        "rows": int(len(pmemo_df)),
        "cols": int(pmemo_df.shape[1]),
        "patched_cols": int(patched_cols),
        "missing_static_sources": sorted(set(missing_in_static)),
        "all_zero_cols_after": zero_cols_after,
        "all_zero_count_after": int(len(zero_cols_after)),
        "output": str(output_csv),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patch PMEmo fused CSV with OpenSMILE-like static features without re-running extraction."
    )
    parser.add_argument("--pmemo-fused", type=Path, required=True, help="Path to pmemo_fused_features.csv")
    parser.add_argument("--static-features", type=Path, required=True, help="Path to PMEmo static_features.csv")
    parser.add_argument("--output", type=Path, default=None, help="Output patched CSV path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output or args.pmemo_fused.with_name("pmemo_fused_features_patched_static.csv")

    result = patch_pmemo_fused_with_static(
        pmemo_fused_csv=args.pmemo_fused,
        static_features_csv=args.static_features,
        output_csv=output,
    )

    print("[OK] PMEmo fused patch complete")
    print(f"  - Rows: {result['rows']}")
    print(f"  - Cols: {result['cols']}")
    print(f"  - Patched OpenSMILE cols: {result['patched_cols']}")
    print(f"  - All-zero cols after patch: {result['all_zero_count_after']}")
    print(f"  - Output: {result['output']}")


if __name__ == "__main__":
    main()
