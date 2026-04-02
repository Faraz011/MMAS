"""Output management for pipeline results."""

import os
import json
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        import numpy as np
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

from pathlib import Path
from datetime import datetime


class PipelineOutputManager:
    """Manages all pipeline outputs (metrics, plots, reports)."""
    
    def __init__(self, base_dir='pipeline_results'):
        """Initialize output manager with timestamped directory."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base_dir = Path(base_dir) / timestamp
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        self.metrics_dir = self.base_dir / "metrics"
        self.plots_dir = self.base_dir / "plots"
        self.reports_dir = self.base_dir / "reports"
        self.models_dir = self.base_dir / "models"
        
        for d in [self.metrics_dir, self.plots_dir, self.reports_dir, self.models_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*70}")
        print(f"OUTPUT DIRECTORY: {self.base_dir}")
        print(f"{'='*70}")
    
    def save_metrics(self, metrics_dict, name='metrics.json'):
        """Save metrics as JSON."""
        path = self.metrics_dir / name
        with open(path, 'w') as f:
            json.dump(metrics_dict, f, indent=2, cls=NumpyEncoder)
        print(f"[OK] Saved metrics to: {path}")
        return path
    
    def save_plot(self, fig, name):
        """Save matplotlib figure."""
        path = self.plots_dir / name
        fig.savefig(path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved plot to: {path}")
        return path
    
    def save_report(self, content, name='report.txt'):
        """Save text report."""
        path = self.reports_dir / name
        with open(path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"[OK] Saved report to: {path}")
        return path
    
    def save_model(self, model, name):
        """Save PyTorch model."""
        import torch
        path = self.models_dir / name
        torch.save(model.state_dict(), path)
        print(f"[OK] Saved model to: {path}")
        return path
    
    def save_summary(self):
        """Save index of all generated files."""
        summary = {
            'timestamp': datetime.now().isoformat(),
            'output_directory': str(self.base_dir),
            'subdirectories': {
                'metrics': str(self.metrics_dir),
                'plots': str(self.plots_dir),
                'reports': str(self.reports_dir),
                'models': str(self.models_dir),
            },
            'files': {
                'metrics': [f.name for f in self.metrics_dir.glob('*')],
                'plots': [f.name for f in self.plots_dir.glob('*')],
                'reports': [f.name for f in self.reports_dir.glob('*')],
                'models': [f.name for f in self.models_dir.glob('*')],
            }
        }
        
        summary_path = self.base_dir / 'SUMMARY.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, cls=NumpyEncoder)
        
        print(f"\n{'='*70}")
        print(f"[OK] OUTPUT SUMMARY SAVED: {summary_path}")
        print(f"{'='*70}")
        return summary_path
    
    def print_index(self):
        """Print index of generated files."""
        print(f"\n{'='*70}")
        print("PIPELINE OUTPUT FILES")
        print(f"{'='*70}")
        print(f"\nLocation: {self.base_dir}\n")
        
        for dir_name, dir_path in [
            ('METRICS', self.metrics_dir),
            ('PLOTS', self.plots_dir),
            ('REPORTS', self.reports_dir),
            ('MODELS', self.models_dir),
        ]:
            files = list(dir_path.glob('*'))
            if files:
                print(f"\n{dir_name}:")
                for f in sorted(files):
                    size = f.stat().st_size / 1024 if f.is_file() else 0
                    print(f"  • {f.name} ({size:.1f} KB)" if f.is_file() else f"  • {f.name}/")
        
        print(f"\n{'='*70}\n")
