"""P0 verification tests: asset loading, MJX compatibility, and TronClient API."""

from __future__ import annotations

import mujoco
import numpy as np

from tron1_agi.harness.tron_client import TronClient
from tron1_agi.paths import tron1_mjcf_path, tron1_mjx_mjcf_path


def test_tron1_mjcf_loads_and_steps():
    xml_path = tron1_mjcf_path()
    assert xml_path.exists(), f"Missing MJCF: {xml_path}"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    assert model.nu == 8
    assert model.nq == 15
    assert model.nv == 14
    for _ in range(10):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))


def test_tron1_mjx_mjcf_loads_and_steps():
    xml_path = tron1_mjx_mjcf_path()
    assert xml_path.exists(), f"Missing MJX MJCF: {xml_path}"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    assert model.nu == 8
    for _ in range(10):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos))


def test_tron_client_exposes_all_control_methods():
    client = TronClient(auto_connect=False)
    required_methods = [
        "connect",
        "close",
        "send",
        "stand",
        "walk",
        "wheel_mode",
        "sit",
        "stair",
        "jump",
        "wall_climb",
        "emgy_stop",
        "enable_camera",
        "disable_camera",
        "enable_imu",
        "disable_imu",
        "enable_odometry",
        "disable_odometry",
        "adjust_height",
        "set_gait",
        "twist",
    ]
    for method in required_methods:
        assert hasattr(client, method) and callable(getattr(client, method)), f"Missing {method}"
