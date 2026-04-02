"""
MMAS Pipeline - Import Verification & Diagnostic Check

Run this to verify all modules are correctly patched and importable:
  python verify_imports.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_import(module_path, items):
    """Test importing items from a module."""
    try:
        module = __import__(module_path, fromlist=items)
        for item in items:
            if not hasattr(module, item):
                return False, f"✗ Missing: {item}"
        return True, f"✓ {module_path}: {', '.join(items)}"
    except Exception as e:
        return False, f"✗ {module_path}: {e}"


def main():
    print("\n" + "="*70)
    print("  MMAS PIPELINE - IMPORT VERIFICATION")
    print("="*70 + "\n")
    
    checks = [
        # Core
        ("mmas", ["MMAS", "MMASConfig", "MMASException"]),
        ("mmas.api", ["MMAS"]),
        ("mmas.models", ["MMASPaths", "MMASScope"]),
        ("mmas.config", ["MMASConfig"]),
        ("mmas.exceptions", ["MMASException", "DatasetNotFoundError"]),
        
        # Data
        ("mmas.data", ["load_deam_annotations", "resolve_deam_paths"]),
        ("mmas.data.deam", ["load_deam_annotations", "resolve_deam_paths"]),
        ("mmas.data.pmemo2019", ["load_pmemo2019_annotations"]),
        ("mmas.data.emomusic", ["load_emomusic_annotations"]),
        
        # Features - Core
        ("mmas.features", ["normalize_01", "standardize_av_tension", "get_midi", "extract_note_density"]),
        ("mmas.features.targets", ["build_song_scope", "normalize_01", "standardize_av_tension"]),
        ("mmas.features.preprocessing", ["normalize_01", "standardize_av_tension", "song_level_split"]),
        ("mmas.features.symbolic", ["get_midi", "extract_note_density"]),
        
        # Features - Acoustic
        ("mmas.features.acoustic", ["load_acoustic_mert", "load_acoustic_opensmile", "extract_mfcc_features"]),
        ("mmas.features.acoustic.mert", ["load_acoustic_mert", "get_mert_encoder"]),
        ("mmas.features.acoustic.opensmile", ["load_acoustic_opensmile"]),
        ("mmas.features.acoustic.mfcc", ["extract_mfcc_features"]),
        
        # Fusion
        ("mmas.fusion.temporal_alignment", ["apply_iot_offset", "temporal_resample", "fuse_acoustic_symbolic"]),
        ("mmas.fusion.feature_fusion", []),  # Optional
        
        # Models - LDA
        ("mmas.models.lda", ["fit_lda_per_target"]),
        
        # Models - Teacher
        ("mmas.models.teacher", ["train_teacher_on_dataset", "TeacherMLP"]),
        
        # Models - Student
        ("mmas.models.student.tcn", ["TCNBlock", "BranchTCN", "TCNCrossAttentionStudent"]),
        ("mmas.models.student.distillation", ["build_distill_windows", "train_student_with_kd"]),
        
        # Analysis
        ("mmas.analysis.metrics", ["pearsonr_safe", "spearmanr_safe", "ccc", "rmse"]),
        ("mmas.analysis.validation", ["train_baseline_svm"]),
        ("mmas.analysis.ablation", ["run_ablation_study"]),
        ("mmas.analysis.lda_analysis", ["extract_lda_weights"]),
        
        # Clinical
        ("mmas.clinical.segmentation", ["segment_song_sections"]),
        ("mmas.clinical.recommendation", ["train_clinical_classifier", "predict_clinical_labels"]),
        ("mmas.clinical.alerts", ["generate_temporal_alerts"]),
        
        # Reporting
        ("mmas.reporting.text_report", ["generate_audio_report"]),
        ("mmas.reporting.html_report", ["render_report_card"]),
        ("mmas.reporting.visualizations", ["plot_index_vs_groundtruth", "plot_feature_weights", "build_radar_chart_base64"]),
        
        # Pipeline
        ("mmas.pipeline.assembly", ["build_target_table"]),
    ]
    
    passed = 0
    failed = 0
    
    for module_path, items in checks:
        if not items:
            continue
        success, msg = test_import(module_path, items)
        print(msg)
        if success:
            passed += 1
        else:
            failed += 1
    
    print("\n" + "="*70)
    print(f"  RESULTS: {passed} passed, {failed} failed")
    print("="*70 + "\n")
    
    if failed == 0:
        print("✓ All imports verified successfully!")
        print("\nYou can now run: python run_full_pipeline.py\n")
        return 0
    else:
        print(f"✗ {failed} import(s) failed - see errors above")
        print("\nFix issues before running the pipeline.\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
