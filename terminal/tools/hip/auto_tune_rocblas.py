#!/usr/bin/env python3
"""Automatic rocBLAS GEMM tuning for ministrata-1034 (Linux & Windows).

Runs `tune_rocblas` for the installed GPU architecture and exact rocBLAS build,
covering both the engine's default shapes and Qwen4-35B-A3B (n_embd=2048) shapes.
Skips tuning automatically if a matching table with Qwen4 rows already exists
unless --force is passed.
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

# Active Qwen4-35B-A3B (n_embd=2048) FP16-out shapes: (N, K, ldy)
QWEN4_SHAPES = [
    (1, 2048, 1),
    (32, 2048, 32),
    (32, 2048, 64),
    (48, 2048, 48),
    (128, 2048, 128),
    (256, 2048, 256),
    (320, 2048, 320),
    (512, 2048, 512),
    (640, 2048, 640),
    (896, 2048, 896),
    (1024, 2048, 1024),
    (2048, 512, 2048),
    (2048, 2048, 2048),
    (2048, 4096, 2048),
    (4096, 2048, 4096),
    (6144, 2048, 6144),
    (8192, 2048, 8192),
    (10240, 320, 10240),
    (10240, 2048, 10240),
]

QWEN4_TOKENS = (128, 256, 512, 768, 1024)
DEFAULT_TOKENS = "256,512,768,1024,1536,2048,4096"


def probe_header(tune_bin: Path, env: dict[str, str]) -> tuple[str, str]:
    """Run a 1-case probe so tune_rocblas writes the exact arch & rocBLAS version."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "probe.txt"
        cmd = [str(tune_bin), "--case", "128,2048,2048,2048", "--tuning-out", str(out)]
        subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for line in out.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("STRATA_ROCBLAS_TUNING_V1 "):
                parts = line.split()
                if len(parts) >= 3:
                    return parts[1], parts[2]
    raise RuntimeError("Could not detect GPU arch and rocBLAS version from tune_rocblas")


def has_qwen4_rows(table: Path) -> bool:
    if not table.exists():
        return False
    qwen_hits = 0
    for line in table.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("f16o ") and " 2048 " in line:
            qwen_hits += 1
    return qwen_hits >= 20


def main() -> int:
    ap = argparse.ArgumentParser(description="Auto-tune rocBLAS table for ministrata-1034")
    ap.add_argument("--tune-bin", required=True, help="Path to tune_rocblas / tune_rocblas.exe")
    ap.add_argument("--out-dir", required=True, help="Directory for <arch>-rocblas-<ver>.txt")
    ap.add_argument("--rocm-lib", default="", help="Optional ROCm lib/bin dir for LD_LIBRARY_PATH/PATH")
    ap.add_argument("--force", action="store_true", help="Re-tune even if a matching table already exists")
    ap.add_argument("--qwen4-only", action="store_true", help="Only tune Qwen4 n_embd=2048 shapes (faster)")
    args = ap.parse_args()

    tune_bin = Path(args.tune_bin).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not tune_bin.exists():
        print(f"auto_tune_rocblas: missing {tune_bin}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    if args.rocm_lib:
        if platform.system() == "Windows":
            env["PATH"] = args.rocm_lib + os.pathsep + env.get("PATH", "")
        else:
            env["LD_LIBRARY_PATH"] = args.rocm_lib + os.pathsep + env.get("LD_LIBRARY_PATH", "")

    print("auto_tune_rocblas: probing GPU arch and rocBLAS version...")
    arch, rb_ver = probe_header(tune_bin, env)
    # Strip trailing dot for filename if rocBLAS version has no git hash suffix (e.g. "5.8.0." -> "5.8.0")
    ver_fname = rb_ver.rstrip(".")
    target = out_dir / f"{arch}-rocblas-{ver_fname}.txt"
    print(f"auto_tune_rocblas: detected arch={arch}, rocBLAS={rb_ver} -> {target.name}")

    if not args.force and has_qwen4_rows(target):
        print(f"auto_tune_rocblas: matching table with Qwen4 shapes already exists ({target}); skipping.")
        return 0

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        header_lines: list[str] = []
        rows: dict[tuple[str, str, str, str, str], str] = {}

        # Preserve any existing rows if table exists for this exact version
        if target.exists():
            for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("#") or line.startswith("STRATA_ROCBLAS_TUNING_V1 "):
                    header_lines.append(line)
                elif line.startswith("f16o "):
                    p = line.split()
                    if len(p) >= 6:
                        rows[(p[0], p[1], p[2], p[3], p[4])] = line

        if not args.qwen4_only:
            def_out = td_path / "default.txt"
            print("auto_tune_rocblas: tuning default dense shapes (1-2 min)...")
            subprocess.run(
                [str(tune_bin), "--tokens", DEFAULT_TOKENS, "--tuning-out", str(def_out)],
                env=env, check=True, stdout=subprocess.DEVNULL,
            )
            for line in def_out.read_text(encoding="utf-8", errors="replace").splitlines():
                if (line.startswith("#") or line.startswith("STRATA_ROCBLAS_TUNING_V1 ")) and not header_lines:
                    pass
                elif line.startswith("f16o "):
                    p = line.split()
                    if len(p) >= 6:
                        rows[(p[0], p[1], p[2], p[3], p[4])] = line
            if not header_lines:
                header_lines = [l for l in def_out.read_text(encoding="utf-8", errors="replace").splitlines()
                                if l.startswith("#") or l.startswith("STRATA_ROCBLAS_TUNING_V1 ")]

        q4_out = td_path / "qwen4.txt"
        cmd = [str(tune_bin)]
        for (N, K, ldy) in QWEN4_SHAPES:
            for T in QWEN4_TOKENS:
                cmd += ["--case", f"{T},{N},{K},{ldy}"]
        cmd += ["--tuning-out", str(q4_out)]
        print(f"auto_tune_rocblas: tuning {len(QWEN4_SHAPES) * len(QWEN4_TOKENS)} Qwen4 shapes (2-4 min)...")
        subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)

        q4_lines = q4_out.read_text(encoding="utf-8", errors="replace").splitlines()
        if not header_lines:
            header_lines = [l for l in q4_lines if l.startswith("#") or l.startswith("STRATA_ROCBLAS_TUNING_V1 ")]
        for line in q4_lines:
            if line.startswith("f16o "):
                p = line.split()
                if len(p) >= 6:
                    rows[(p[0], p[1], p[2], p[3], p[4])] = line

        merged = "\n".join(header_lines + [rows[k] for k in sorted(rows)]) + "\n"
        target.write_text(merged, encoding="utf-8")
        print(f"auto_tune_rocblas: wrote {len(rows)} tuned rows to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
