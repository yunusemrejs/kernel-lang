"""Resumable downloader & verifier for Qwen3.5-9B GGUF (Q4_K_M) and MLX-4bit into gitignored models/."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Disable hf_xet by default when direct HTTPS CDN is faster; allow override via env.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from model.telemetry import capture_system_telemetry  # noqa: E402

GGUF_REPO = "unsloth/Qwen3.5-9B-GGUF"
GGUF_FILE = "Qwen3.5-9B-Q4_K_M.gguf"
MLX_REPO = "lmstudio-community/Qwen3.5-9B-MLX-4bit"

DEFAULT_GGUF_DIR = _REPO_ROOT / "models" / "qwen3.5-9b-gguf"
DEFAULT_MLX_DIR = _REPO_ROOT / "models" / "qwen3.5-9b-mlx-4bit"
MIN_FREE_GIB = 10.0


def _dir_size_excluding_cache(root: Path) -> tuple[int, list[dict[str, Any]]]:
    total = 0
    files: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and ".cache" not in p.parts:
            sz = p.stat().st_size
            total += sz
            files.append(
                {
                    "relpath": str(p.relative_to(root)),
                    "bytes": sz,
                    "gb": round(sz / 1e9, 4),
                    "gib": round(sz / (1024**3), 4),
                }
            )
    return total, files


def _check_disk_guard(telemetry: dict[str, Any], stage: str, min_free_gib: float) -> float:
    avail_gib = float(telemetry["disk_home"].get("avail_gib", 0.0))
    if avail_gib < min_free_gib:
        raise RuntimeError(
            f"Disk guard triggered ({stage}): only {avail_gib:.2f} GiB free (< {min_free_gib:.1f} GiB required)"
        )
    return avail_gib


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Qwen3.5-9B GGUF and MLX-4bit into models/")
    parser.add_argument("--gguf-dir", type=Path, default=DEFAULT_GGUF_DIR)
    parser.add_argument("--gguf-file", type=str, default=GGUF_FILE)
    parser.add_argument("--mlx-dir", type=Path, default=DEFAULT_MLX_DIR)
    parser.add_argument("--skip-gguf", action="store_true")
    parser.add_argument("--skip-mlx", action="store_true")
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / "tmp" / "download_manifest.json")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download, snapshot_download

    before = capture_system_telemetry(_REPO_ROOT)
    min_pre = MIN_FREE_GIB + (6.5 if args.skip_mlx else 12.0)
    before_gib = _check_disk_guard(before, "pre-download", min_pre)
    print(f"[disk] Pre-download free: {before_gib:.2f} GiB", flush=True)

    gguf_file = args.gguf_file
    gguf_path = args.gguf_dir / gguf_file
    gguf_sec = 0.0
    if not args.skip_gguf:
        args.gguf_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        print(f"[1/2] Downloading {GGUF_REPO}/{gguf_file} -> {gguf_path} ...", flush=True)
        hf_hub_download(repo_id=GGUF_REPO, filename=gguf_file, local_dir=str(args.gguf_dir))
        gguf_sec = time.perf_counter() - t0
        mid = capture_system_telemetry(_REPO_ROOT)
        _check_disk_guard(mid, "post-gguf", MIN_FREE_GIB + (0.0 if args.skip_mlx else 6.5))

    mlx_sec = 0.0
    if not args.skip_mlx:
        args.mlx_dir.mkdir(parents=True, exist_ok=True)
        t1 = time.perf_counter()
        print(f"[2/2] Downloading {MLX_REPO} -> {args.mlx_dir} ...", flush=True)
        snapshot_download(repo_id=MLX_REPO, local_dir=str(args.mlx_dir))
        mlx_sec = time.perf_counter() - t1

    after = capture_system_telemetry(_REPO_ROOT)
    after_gib = _check_disk_guard(after, "post-download", MIN_FREE_GIB)

    gguf_bytes = gguf_path.stat().st_size if gguf_path.exists() else 0
    mlx_bytes, mlx_files = _dir_size_excluding_cache(args.mlx_dir) if args.mlx_dir.exists() else (0, [])

    manifest: dict[str, Any] = {
        "disk_before": before["disk_home"],
        "disk_after": after["disk_home"],
        "min_free_gib_guard": MIN_FREE_GIB,
        "disk_guard_passed": after_gib >= MIN_FREE_GIB,
        "gguf": {
            "repo": GGUF_REPO,
            "file": gguf_file,
            "path": str(gguf_path),
            "exists": gguf_path.exists(),
            "bytes": gguf_bytes,
            "gb": round(gguf_bytes / 1e9, 4),
            "gib": round(gguf_bytes / (1024**3), 4),
            "download_s": round(gguf_sec, 2),
        },
        "mlx_4bit": {
            "repo": MLX_REPO,
            "dir": str(args.mlx_dir),
            "exists": args.mlx_dir.exists(),
            "total_bytes": mlx_bytes,
            "total_gb": round(mlx_bytes / 1e9, 4),
            "total_gib": round(mlx_bytes / (1024**3), 4),
            "files": mlx_files,
            "download_s": round(mlx_sec, 2),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} | Disk free after: {after_gib:.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
