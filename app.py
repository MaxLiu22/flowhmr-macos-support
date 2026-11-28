"""FlowHMR web demo: drop a video into the page, get SMPL-H motion in a 3D viewer.

Usage (from the repo root, V2M env):
    python app.py                                 # checkpoints/flowhmr_latest, port 8080
    python app.py --ckpt <ckpt> --port 8080 --device cuda:0

Options: python app.py --help. Implementation: tools/web/server.py.
"""
import os
import runpy
import sys

if __name__ == "__main__":
    _repo_root = os.path.dirname(os.path.abspath(__file__))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    if sys.platform == "darwin":
        from macos_support import default_device, enable_mps_support
        if not any(a in ("-h", "--help") for a in sys.argv[1:]):
            enable_mps_support()
            if not any(a == "--device" or a.startswith("--device=") for a in sys.argv[1:]):
                sys.argv.extend(["--device", default_device()])
    runpy.run_path(os.path.join(_repo_root, "tools", "web", "server.py"),
                   run_name="__main__")
