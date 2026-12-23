"""Regenerate Python gRPC stubs for Star Citizen Local Telemetry `.proto` files.

Usage:
    python scripts/regen_sc_proto.py [--version v5_0_4] [--sdk-tag sc-5.0.4] [--download]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
PROTO_REL_PATHS = (
    "sc/game/telemetry/v1/api.proto",
    "sc/game/telemetry/v1/types.proto",
)
RAW_GITHUB_BASE = (
    "https://raw.githubusercontent.com/cig-oss/starcitizen-sdk/{tag}/"
    "crates/sc-telemetry-proto/proto/{rel}"
)


def _ensure_init_files(version_dir: Path) -> None:
    """Ensure every directory from drivers/sc_proto down to .../v1 is a Python package."""
    sc_proto_root = version_dir.parent
    pkg_dirs = [
        sc_proto_root,
        version_dir,
        version_dir / "sc",
        version_dir / "sc" / "game",
        version_dir / "sc" / "game" / "telemetry",
        version_dir / "sc" / "game" / "telemetry" / "v1",
    ]
    for d in pkg_dirs:
        d.mkdir(parents=True, exist_ok=True)
        init_file = d / "__init__.py"
        if not init_file.exists():
            init_file.write_text("", encoding="utf-8")


def _download_protos(version_dir: Path, sdk_tag: str) -> None:
    for rel in PROTO_REL_PATHS:
        url = RAW_GITHUB_BASE.format(tag=sdk_tag, rel=rel)
        target = version_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url} -> {target.relative_to(REPO_ROOT)}")
        urllib.request.urlretrieve(url, target)


def _rewrite_package_imports(version_dir: Path, version_pkg: str) -> None:
    """Rewrite protoc's top-level `from sc.game.telemetry.v1 import ...` to package-qualified imports."""
    v1_dir = version_dir / "sc" / "game" / "telemetry" / "v1"
    target_prefix = f"drivers.sc_proto.{version_pkg}.sc.game.telemetry.v1"
    pattern = re.compile(r"^from sc\.game\.telemetry\.v1 import ", re.MULTILINE)
    for py_file in (v1_dir / "api_pb2.py", v1_dir / "api_pb2_grpc.py", v1_dir / "types_pb2.py"):
        if not py_file.exists():
            continue
        orig = py_file.read_text(encoding="utf-8")
        updated = pattern.sub(f"from {target_prefix} import ", orig)
        if updated != orig:
            py_file.write_text(updated, encoding="utf-8")


def regenerate(version_pkg: str = "v5_0_4", sdk_tag: str = "sc-5.0.4", *, download: bool = False) -> None:
    version_dir = REPO_ROOT / "drivers" / "sc_proto" / version_pkg
    _ensure_init_files(version_dir)
    if download:
        _download_protos(version_dir, sdk_tag)

    cmd = [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
        f"-I{version_dir}",
        f"--python_out={version_dir}",
        f"--grpc_python_out={version_dir}",
        *PROTO_REL_PATHS,
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
    _rewrite_package_imports(version_dir, version_pkg)
    print(f"Generated SC telemetry stubs in {version_dir.relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate Star Citizen gRPC telemetry stubs.")
    parser.add_argument("--version", default="v5_0_4", help="Version subfolder under drivers/sc_proto/ (e.g. v5_0_4)")
    parser.add_argument("--sdk-tag", default="sc-5.0.4", help="CIG starcitizen-sdk git tag when using --download")
    parser.add_argument("--download", action="store_true", help="Download .proto files from GitHub before compiling")
    args = parser.parse_args()
    regenerate(version_pkg=args.version, sdk_tag=args.sdk_tag, download=args.download)


if __name__ == "__main__":
    main()
