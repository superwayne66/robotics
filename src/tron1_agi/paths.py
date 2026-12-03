"""Canonical asset, config, and output path utilities."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def assets_dir() -> Path:
    return repo_root() / "assets" / "tron1"


def tron1_mjcf_path() -> Path:
    return assets_dir() / "mjcf" / "robot.xml"


def tron1_mjx_mjcf_path() -> Path:
    return assets_dir() / "mjcf" / "robot_mjx.xml"


def tron1_meshes_dir() -> Path:
    return assets_dir() / "meshes"


def configs_dir() -> Path:
    return repo_root() / "configs"


def results_dir() -> Path:
    path = repo_root() / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path
