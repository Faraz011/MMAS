"""
MMAS Pipeline Setup - Fix Environment & Install Dependencies

This script will:
1. Create/activate virtual environment
2. Install all required packages
3. Fix numpy compatibility issues
4. Verify all imports work

Run with: python setup_environment.py
"""

import subprocess
import sys
from pathlib import Path
import os


def run_command(cmd, description, shell=False):
    """Run a command and report status."""
    print(f"\n[*] {description}...")
    try:
        result = subprocess.run(
            cmd if shell else cmd.split(),
            shell=shell,
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).parent)
        )
        if result.returncode == 0:
            print(f"    ✓ Success")
            return True
        else:
            print(f"    ✗ Failed: {result.stderr[:200]}")
            return False
    except Exception as e:
        print(f"    ✗ Error: {e}")
        return False


def main():
    print("\n" + "="*70)
    print("  MMAS PIPELINE - ENVIRONMENT SETUP")
    print("="*70)
    
    root = Path(__file__).parent
    venv_path = root / "venv"
    is_windows = sys.platform == "win32"
    
    # Step 1: Create virtual environment
    print(f"\n[1] Virtual Environment Setup")
    print(f"    Location: {venv_path}")
    
    if venv_path.exists():
        print(f"    ✓ Already exists (skipping)")
    else:
        if run_command([sys.executable, "-m", "venv", str(venv_path)], 
                       "Creating virtual environment"):
            print(f"    ✓ Created at {venv_path}")
        else:
            print(f"    ✗ Failed to create venv")
            return 1
    
    # Determine pip executable
    if is_windows:
        pip_exe = venv_path / "Scripts" / "pip.exe"
        python_exe = venv_path / "Scripts" / "python.exe"
    else:
        pip_exe = venv_path / "bin" / "pip"
        python_exe = venv_path / "bin" / "python"
    
    print(f"    Python: {python_exe}")
    print(f"    Pip: {pip_exe}")
    
    # Step 2: Upgrade pip
    print(f"\n[2] Upgrading pip")
    run_command([str(pip_exe), "install", "--upgrade", "pip"], 
                "Upgrading pip")
    
    # Step 3: Install numpy first (core dependency)
    print(f"\n[3] Installing core dependencies")
    run_command([str(pip_exe), "install", "--upgrade", "numpy==1.24.3", "setuptools"],
                "Installing numpy (compatible version)")
    
    # Step 4: Install all requirements
    print(f"\n[4] Installing requirements.txt")
    req_file = root / "requirements.txt"
    if req_file.exists():
        run_command([str(pip_exe), "install", "-r", str(req_file)],
                    "Installing all dependencies from requirements.txt")
    else:
        print(f"    ⚠ requirements.txt not found, installing defaults...")
        deps = [
            "numpy==1.24.3",
            "pandas>=1.5.0",
            "scipy>=1.10.0",
            "scikit-learn>=1.3.0",
            "torch>=2.0.0",
            "transformers>=4.30.0",
            "librosa>=0.10.0",
            "matplotlib>=3.7.0",
            "seaborn>=0.12.0",
        ]
        for dep in deps:
            run_command([str(pip_exe), "install", dep],
                        f"Installing {dep}")
    
    # Step 5: Verify imports
    print(f"\n[5] Verifying imports...")
    verify_script = root / "verify_imports.py"
    result = subprocess.run(
        [str(python_exe), str(verify_script)],
        capture_output=True,
        text=True
    )
    
    if "All imports verified" in result.stdout:
        print(f"    ✓ All imports verified!")
    else:
        print(f"    ⚠ Some imports may fail (see below for details)")
        print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
    
    # Step 6: Summary
    print("\n" + "="*70)
    print("  SETUP COMPLETE")
    print("="*70)
    
    if is_windows:
        activate_cmd = f"{venv_path}\\Scripts\\activate.bat"
    else:
        activate_cmd = f"source {venv_path}/bin/activate"
    
    print(f"\nTo activate the environment, run:")
    print(f"  {activate_cmd}")
    print(f"\nThen run the full pipeline:")
    print(f"  python run_full_pipeline.py")
    print()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
