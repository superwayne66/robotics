"""Thread-safe persistent WebSocket client for LimX TRON1 robots.

Fixes missing command wrappers from earlier utilities (wheel_mode, jump,
wall_climb, enable_camera, disable_camera) and adds firmware-configurable
command overrides, connection lifecycle helpers, and latency/ACK tracking.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

try:
    import websocket  # pip install websocket-client
except ImportError as exc:  # pragma: no cover - optional runtime guard
    websocket = None  # type: ignore[assignment]
    _WS_IMPORT_ERR: Optional[Exception] = exc
else:
    _WS_IMPORT_ERR = None


def _csv_env(name: str, default: List[str]) -> List[str]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


class TronClient:
    """Persistent WebSocket client for TRON1 telemetry and command dispatch."""

    def __init__(
        self,
        ws_url: str = "ws://10.192.1.2:5000",
        accid: str = "WF_TRON1A_377",
        on_status: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_message: Optional[Callable[[Dict[str, Any]], None]] = None,
        auto_connect: bool = True,
        connect_timeout: float = 3.0,
    ) -> None:
        self.ws_url = ws_url
        self.accid = accid
        self.on_status = on_status
        self.on_message_cb = on_message
        self.connect_timeout = float(connect_timeout)

        self._app: Any = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._connected_evt = threading.Event()
        self._last_status: Optional[Dict[str, Any]] = None
        self._last_rx_time: float = 0.0
        self._tx_count: int = 0
        self._rx_count: int = 0
        self._log_twist = os.environ.get("TRON_LOG_TWIST", "0") == "1"

        # Firmware-overridable command names
        self._cmd_stand = os.environ.get("TRON_CMD_STAND_MODE", "request_stand_mode")
        self._cmd_walk = os.environ.get("TRON_CMD_WALK_MODE", "request_walk_mode")
        self._cmd_wheel = os.environ.get("TRON_CMD_WHEEL_MODE", "request_wheel_mode")
        self._cmd_stair = os.environ.get("TRON_CMD_STAIR_MODE", "request_stair_mode")
        self._cmd_sit = os.environ.get("TRON_CMD_SIT_MODE", "request_sitdown")
        self._cmd_jump = os.environ.get("TRON_CMD_JUMP", "request_jump")
        self._cmd_wall_climb = os.environ.get("TRON_CMD_WALL_CLIMB", "request_wall_climb")
        self._cmd_enable_cam = _csv_env("TRON_CMD_ENABLE_CAMERA", ["request_enable_camera"])[0]
        self._cmd_disable_cam = _csv_env("TRON_CMD_DISABLE_CAMERA", ["request_disable_camera"])[0]

        if auto_connect:
            self.connect()

    @property
    def connected(self) -> bool:
        return self._connected_evt.is_set()

    @property
    def last_status(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._last_status) if self._last_status is not None else None

    @property
    def last_rx_age_s(self) -> float:
        with self._lock:
            if self._last_rx_time <= 0.0:
                return float("inf")
            return max(0.0, time.time() - self._last_rx_time)

    @property
    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"tx_count": self._tx_count, "rx_count": self._rx_count}

    def _handle_message(self, _ws: Any, message: str) -> None:
        try:
            data = json.loads(message)
        except json.JSONDecodeError:
            data = {"raw": message}

        now = time.time()
        with self._lock:
            self._rx_count += 1
            self._last_rx_time = now

        title = data.get("title")
        if title == "notify_robot_info":
            d = data.get("data", {}) or {}
            status = {
                "battery": d.get("battery"),
                "status": d.get("status"),
                "imu": d.get("imu"),
                "camera": d.get("camera"),
                "motor": d.get("motor"),
                "sw_version": d.get("sw_version"),
                "timestamp": data.get("timestamp"),
                "qpos": d.get("qpos"),
                "qvel": d.get("qvel"),
                "base_rpy": d.get("base_rpy"),
            }
            with self._lock:
                self._last_status = status
            if self.on_status:
                try:
                    self.on_status(status)
                except Exception as exc:
                    print("on_status callback error:", exc)
        else:
            if self.on_message_cb:
                try:
                    self.on_message_cb(data)
                except Exception as exc:
                    print("on_message callback error:", exc)

    def _on_open(self, _ws: Any) -> None:
        self._connected_evt.set()

    def _on_close(self, *_args: Any) -> None:
        self._connected_evt.clear()

    def connect(self) -> None:
        if self._connected_evt.is_set():
            return
        if websocket is None:
            raise RuntimeError("Missing dependency: pip install websocket-client") from _WS_IMPORT_ERR

        self._app = websocket.WebSocketApp(
            self.ws_url,
            on_open=self._on_open,
            on_message=self._handle_message,
            on_close=self._on_close,
        )
        self._thread = threading.Thread(
            target=lambda: self._app.run_forever(ping_interval=10, ping_timeout=5),
            daemon=True,
        )
        self._thread.start()
        if not self._connected_evt.wait(timeout=self.connect_timeout):
            raise ConnectionError(f"Could not connect to {self.ws_url} within {self.connect_timeout:.1f}s.")

    def close(self) -> None:
        if self._app is not None:
            try:
                self._app.close()
            except Exception:
                pass
        self._connected_evt.clear()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    @staticmethod
    def _guid() -> str:
        return str(uuid.uuid4())

    def send(self, title: str, data: Optional[Dict[str, Any]] = None) -> str:
        if not self._connected_evt.is_set():
            self.connect()
        guid = self._guid()
        payload = {
            "accid": self.accid,
            "title": title,
            "timestamp": int(time.time() * 1000),
            "guid": guid,
            "data": data or {},
        }
        msg = json.dumps(payload, ensure_ascii=False)
        if title != "request_twist" or self._log_twist:
            print(f"[TRON TX] {title} {data or {}}")
        with self._lock:
            self._tx_count += 1
        self._app.send(msg)
        return guid

    # Locomotion & posture mode wrappers (return command name sent)
    def stand(self) -> str:
        self.send(self._cmd_stand)
        return self._cmd_stand

    def walk(self) -> str:
        self.send(self._cmd_walk)
        return self._cmd_walk

    def wheel_mode(self) -> str:
        self.send(self._cmd_wheel)
        return self._cmd_wheel

    def sit(self) -> str:
        self.send(self._cmd_sit)
        return self._cmd_sit

    def stair(self) -> str:
        self.send(self._cmd_stair)
        return self._cmd_stair

    def jump(self) -> str:
        self.send(self._cmd_jump)
        return self._cmd_jump

    def wall_climb(self) -> str:
        self.send(self._cmd_wall_climb)
        return self._cmd_wall_climb

    def emgy_stop(self) -> str:
        self.send("request_emgy_stop")
        return "request_emgy_stop"

    # Sensor & hardware interface wrappers
    def enable_camera(self) -> str:
        self.send(self._cmd_enable_cam)
        return self._cmd_enable_cam

    def disable_camera(self) -> str:
        self.send(self._cmd_disable_cam)
        return self._cmd_disable_cam

    def enable_imu(self) -> str:
        self.send("request_enable_imu")
        return "request_enable_imu"

    def disable_imu(self) -> str:
        self.send("request_disable_imu")
        return "request_disable_imu"

    def enable_odometry(self) -> str:
        self.send("request_enable_odometry")
        return "request_enable_odometry"

    def disable_odometry(self) -> str:
        self.send("request_disable_odometry")
        return "request_disable_odometry"

    def adjust_height(self, height_m: float) -> str:
        self.send("request_adjust_height", {"height": float(height_m)})
        return "request_adjust_height"

    def set_gait(self, gait: str) -> str:
        self.send("request_set_gait", {"gait": str(gait)})
        return "request_set_gait"

    def twist(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> str:
        self.send("request_twist", {"x": float(x), "y": float(y), "z": float(z)})
        return "request_twist"
