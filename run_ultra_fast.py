#!/usr/bin/env python3
"""
PPE Compliance Monitoring System - Ultra Fast Launcher
Launch the fastest version with cancellation support
"""

import os
import subprocess
import sys
from pathlib import Path


def main():
    """Launch ultra-fast version."""
    print("PPE Monitor Pro - Ultra Fast")
    print("   Lightning speed | Cancellation support | Modern UI")
    print("=" * 55)

    if not Path("app_ultra_fast.py").exists():
        print("ERROR: app_ultra_fast.py not found")
        if Path("app_optimized.py").exists():
            print("Using optimized version instead...")
            app_file = "app_optimized.py"
        elif Path("app.py").exists():
            print("Using standard version instead...")
            app_file = "app.py"
        else:
            print("ERROR: No application files found")
            return
    else:
        app_file = "app_ultra_fast.py"

    if Path("best.pt").exists():
        print("Model file found")
    else:
        print("WARNING: Model file 'best.pt' not found")
        if sys.stdin.isatty():
            response = input("Continue anyway? (y/n): ")
            if response.lower() not in ["y", "yes"]:
                return
        else:
            print("Continuing without the PPE model file because stdin is non-interactive.")

    print(f"\nStarting {app_file}...")
    print("Open at: http://localhost:8501")
    print("Press Ctrl+C to stop")
    print("-" * 55)

    streamlit_home = Path.cwd()
    streamlit_dir = streamlit_home / ".streamlit"
    streamlit_dir.mkdir(exist_ok=True)
    credentials_file = streamlit_dir / "credentials.toml"
    if not credentials_file.exists():
        credentials_file.write_text("[general]\nemail = \"\"\n", encoding="utf-8")

    env = os.environ.copy()
    env["HOME"] = str(streamlit_home)
    env["USERPROFILE"] = str(streamlit_home)

    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                app_file,
                "--server.port=8501",
                "--browser.gatherUsageStats=false",
            ],
            env=env,
        )
    except KeyboardInterrupt:
        print("\nStopped")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
