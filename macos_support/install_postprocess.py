"""Build and install optional post-processing (KimodoMotionCorrection + RGBMocapCorrection)
on macOS Apple Silicon without modifying files inside ``third_party/``.

Copies ``third_party/KimodoMotionCorrection`` into a temporary build directory,
applies arm64 build patches (no x86 ISA flags, Clang FORCE_INLINE, sse2neon),
and installs both packages into the active Python environment.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Stable single-header SSE→NEON bridge used only in the temporary arm64 build copy.
SSE2NEON_URL = (
    "https://raw.githubusercontent.com/DLTcollab/sse2neon/"
    "v1.8.0/sse2neon.h"
)


def _pip_install(*args: str) -> None:
    """Prefer ``python -m pip``; fall back to ``uv pip`` for uv-managed venvs."""
    pip_cmd = [sys.executable, "-m", "pip", "install", *args]
    try:
        subprocess.check_call(pip_cmd)
        return
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Neither python -m pip nor uv is available to install packages")
    subprocess.check_call([uv, "pip", "install", "--python", sys.executable, *args])


def _patch_arm64_kimodo(kimodo_tmp: Path) -> None:
    cmake_file = kimodo_tmp / "CMakeLists.txt"
    text = cmake_file.read_text()
    patched = text.replace("-msse4.1 -mavx", "")
    if patched != text:
        cmake_file.write_text(patched)
        print("[macos_support] Removed x86-only -msse4.1 -mavx flags in temporary build copy")

    # Upstream only defines FORCE_INLINE for MSVC/GCC; Apple Clang sets COMPILER_CLANG only.
    compiler_h = kimodo_tmp / "src" / "cpp" / "Compiler.h"
    compiler_text = compiler_h.read_text()
    if "defined(COMPILER_CLANG)" not in compiler_text.split("FORCE_INLINE")[0][-200:]:
        needle = (
            "#if defined(COMPILER_MSVC)\n"
            "\t#define FORCE_INLINE __forceinline\n"
            "#elif defined(COMPILER_GNUC)\n"
            "\t#define FORCE_INLINE inline __attribute__((always_inline))\n"
            "#endif"
        )
        replacement = (
            "#if defined(COMPILER_MSVC)\n"
            "\t#define FORCE_INLINE __forceinline\n"
            "#elif defined(COMPILER_GNUC) || defined(COMPILER_CLANG)\n"
            "\t#define FORCE_INLINE inline __attribute__((always_inline))\n"
            "#endif"
        )
        if needle not in compiler_text:
            raise RuntimeError("Unexpected Compiler.h; cannot patch FORCE_INLINE for Clang")
        compiler_h.write_text(compiler_text.replace(needle, replacement))
        print("[macos_support] Patched FORCE_INLINE for Clang in temporary build copy")

    # Kimodo math uses SSE intrinsics; map them to NEON on Apple Silicon.
    simd_h = kimodo_tmp / "src" / "cpp" / "Math" / "SIMD.h"
    sse2neon = kimodo_tmp / "src" / "cpp" / "Math" / "sse2neon.h"
    print(f"[macos_support] Downloading sse2neon -> {sse2neon.name}")
    with urllib.request.urlopen(SSE2NEON_URL, timeout=60) as resp:
        sse2neon.write_bytes(resp.read())
    simd_text = simd_h.read_text()
    if "#include <immintrin.h>" not in simd_text:
        raise RuntimeError("Unexpected SIMD.h; missing immintrin include")
    simd_h.write_text(simd_text.replace('#include <immintrin.h>', '#include "sse2neon.h"'))
    print("[macos_support] Redirected SIMD.h to sse2neon.h in temporary build copy")

    # sse2neon does not implement AVX _mm_permutevar_ps; replace the one call site.
    vector_inl = kimodo_tmp / "src" / "cpp" / "Math" / "Vector.inl"
    inl = vector_inl.read_text()
    old_swizzle = """    FORCE_INLINE Vector Vector::Swizzle(uint32_t xIdx, uint32_t yIdx, uint32_t zIdx, uint32_t wIdx) const
    {
        ASSERT(xIdx < 4 && yIdx < 4 && zIdx < 4 && wIdx < 4);
        uint32_t const elem[4] = { xIdx, yIdx, zIdx, wIdx };
        __m128i vControl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&elem[0]));
        return _mm_permutevar_ps(m_data, vControl);
    }"""
    new_swizzle = """    FORCE_INLINE Vector Vector::Swizzle(uint32_t xIdx, uint32_t yIdx, uint32_t zIdx, uint32_t wIdx) const
    {
        ASSERT(xIdx < 4 && yIdx < 4 && zIdx < 4 && wIdx < 4);
        // Portable fallback: AVX _mm_permutevar_ps is unavailable via sse2neon.
        alignas(16) float src[4];
        alignas(16) float dst[4];
        _mm_store_ps(src, m_data);
        dst[0] = src[xIdx];
        dst[1] = src[yIdx];
        dst[2] = src[zIdx];
        dst[3] = src[wIdx];
        return _mm_load_ps(dst);
    }"""
    if old_swizzle not in inl:
        raise RuntimeError("Unexpected Vector.inl; cannot patch Swizzle for arm64")
    vector_inl.write_text(inl.replace(old_swizzle, new_swizzle))
    print("[macos_support] Patched Vector::Swizzle to avoid _mm_permutevar_ps")

    # Apple Clang needs <cstdlib> for labs/llabs (glibc/MSVC pull it in transitively).
    scalar_h = kimodo_tmp / "src" / "cpp" / "Math" / "Scalar.h"
    scalar = scalar_h.read_text()
    if "#include <cstdlib>" not in scalar:
        if "#include <stdint.h>" not in scalar:
            raise RuntimeError("Unexpected Scalar.h; cannot add cstdlib include")
        scalar_h.write_text(scalar.replace("#include <stdint.h>", "#include <stdint.h>\n#include <cstdlib>"))
        print("[macos_support] Added <cstdlib> to Scalar.h for labs/llabs")


def main() -> None:
    kimodo_src = REPO_ROOT / "third_party" / "KimodoMotionCorrection"
    rgbmocap_src = REPO_ROOT / "third_party" / "RGBMocapCorrection"
    if not kimodo_src.is_dir() or not rgbmocap_src.is_dir():
        sys.exit("Missing third_party/KimodoMotionCorrection or third_party/RGBMocapCorrection")

    _pip_install("pybind11==2.11.1")

    with tempfile.TemporaryDirectory(prefix="kimodo_arm64_") as tmp:
        kimodo_tmp = Path(tmp) / "KimodoMotionCorrection"
        shutil.copytree(kimodo_src, kimodo_tmp)
        if platform.machine().lower() in ("arm64", "aarch64"):
            _patch_arm64_kimodo(kimodo_tmp)

        _pip_install("--no-build-isolation", "--no-deps", str(kimodo_tmp))

    _pip_install("--no-build-isolation", "--no-deps", str(rgbmocap_src))
    print("[macos_support] Post-processing packages installed successfully.")


if __name__ == "__main__":
    main()
