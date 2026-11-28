"""Build and install optional post-processing (KimodoMotionCorrection + RGBMocapCorrection)
on macOS Apple Silicon without modifying files inside ``third_party/``.

Copies ``third_party/KimodoMotionCorrection`` into a temporary build directory,
removes the x86-only ``-msse4.1 -mavx`` compiler flags on arm64, and installs
both packages into the active Python environment.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    kimodo_src = REPO_ROOT / "third_party" / "KimodoMotionCorrection"
    rgbmocap_src = REPO_ROOT / "third_party" / "RGBMocapCorrection"
    if not kimodo_src.is_dir() or not rgbmocap_src.is_dir():
        sys.exit("Missing third_party/KimodoMotionCorrection or third_party/RGBMocapCorrection")

    subprocess.check_call([sys.executable, "-m", "pip", "install", "pybind11==2.11.1"])

    with tempfile.TemporaryDirectory(prefix="kimodo_arm64_") as tmp:
        kimodo_tmp = Path(tmp) / "KimodoMotionCorrection"
        shutil.copytree(kimodo_src, kimodo_tmp)
        if platform.machine().lower() in ("arm64", "aarch64"):
            cmake_file = kimodo_tmp / "CMakeLists.txt"
            text = cmake_file.read_text()
            patched = text.replace("-msse4.1 -mavx", "")
            if patched != text:
                cmake_file.write_text(patched)
                print("[macos_support] Removed x86-only -msse4.1 -mavx flags in temporary build copy")

        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", str(kimodo_tmp)]
        )

    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", str(rgbmocap_src)]
    )
    print("[macos_support] Post-processing packages installed successfully.")


if __name__ == "__main__":
    main()
