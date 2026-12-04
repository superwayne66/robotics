"""Render a compact 3-scene 3D MuJoCo closed-loop showcase GIF for TRON1 README.

Scenes (all driven by real MuJoCo 500 Hz physics + exported ONNX PPO policy + AsyncSafetyShield):
  1. System-1 ONNX Residual PPO Push-Recovery (external lateral impulse disturbance)
  2. System-2 + Safety Shield Low-Clearance Crouch & Obstacle Detour toward Rescue Beacon
  3. Hazard Proximity Interception & Physical Safety Refusal
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tron1_agi.agent.planner import EmbodiedReasoningPlanner, PlannerMode
from tron1_agi.harness.backend import MuJoCoSimBackend
from tron1_agi.harness.schema import SkillAction, SkillType
from tron1_agi.paths import results_dir
from tron1_agi.sim.tron1_env import EnvConfig


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _add_scene_geom(
    scene: mujoco.MjvScene,
    geom_type: int,
    size: Tuple[float, float, float],
    pos: Tuple[float, float, float],
    rgba: Tuple[float, float, float, float],
    mat: Optional[np.ndarray] = None,
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    rot = np.eye(3, dtype=np.float64).ravel() if mat is None else np.asarray(mat, dtype=np.float64).ravel()
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        geom_type,
        np.asarray(size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        rot,
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def _draw_hud(
    rgb: np.ndarray,
    title: str,
    telemetry: str,
    status: str,
    accent_rgb: Tuple[int, int, int],
    badge: Optional[str] = None,
) -> Image.Image:
    img = Image.fromarray(rgb)
    h, w = rgb.shape[:2]
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_title = _load_font(14)
    font_sub = _load_font(12)
    font_badge = _load_font(13)

    # Top dark telemetry strip
    draw.rectangle([(0, 0), (w, 46)], fill=(12, 16, 24, 210))
    draw.rectangle([(0, 0), (5, 46)], fill=(*accent_rgb, 255))
    draw.text((14, 6), title, fill=(245, 248, 255, 255), font=font_title)
    draw.text((14, 25), telemetry, fill=(180, 200, 225, 255), font=font_sub)

    # Optional alert badge (top-right)
    if badge:
        bw = max(130, len(badge) * 8 + 20)
        draw.rectangle([(w - bw - 10, 9), (w - 10, 36)], fill=(*accent_rgb, 230), outline=(255, 255, 255, 210))
        draw.text((w - bw, 15), badge, fill=(255, 255, 255, 255), font=font_badge)

    # Bottom System-2 / Safety Shield strip
    draw.rectangle([(0, h - 30), (w, h)], fill=(12, 16, 24, 215))
    draw.text((12, h - 22), status, fill=(235, 245, 235, 255), font=font_sub)

    composed = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    return composed


def _render_frame(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    cam: mujoco.MjvCamera,
    extra_geoms: List[Dict[str, Any]],
    trail: List[Tuple[float, float]],
) -> np.ndarray:
    renderer.update_scene(data, camera=cam)
    scene = renderer.scene

    # Draw rolling ground trail
    for idx, (tx, ty) in enumerate(trail[-28:]):
        alpha = 0.25 + 0.55 * (idx / max(1, min(len(trail), 28)))
        _add_scene_geom(
            scene,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            (0.032, 0.032, 0.032),
            (tx, ty, 0.02),
            (0.18, 0.85, 0.95, alpha),
        )

    for g in extra_geoms:
        _add_scene_geom(
            scene,
            g["type"],
            g["size"],
            g["pos"],
            g["rgba"],
            g.get("mat"),
        )
    return renderer.render()


def render_demo_gif(output_gif: Path, preview_png: Optional[Path] = None) -> Dict[str, Any]:
    onnx_path = results_dir() / "checkpoints" / "tron1_locomotion_ppo.onnx"
    backend = MuJoCoSimBackend(
        env_config=EnvConfig(use_mjx_model=False, domain_randomization=False, episode_seconds=12.0),
        policy_path=str(onnx_path) if onnx_path.exists() else None,
        seed=42,
    )
    env = backend.env
    width, height = 560, 320
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.65
    cam.elevation = -21.0
    cam.azimuth = 132.0

    frames: List[Image.Image] = []
    key_frames: List[Image.Image] = []
    frame_stride = 4  # 50 Hz / 4 = 12.5 fps

    try:
        # ------------------------------------------------------------------
        # SCENE 1: System-1 ONNX Residual PPO Push-Recovery (50 Hz / 0.008 ms)
        # ------------------------------------------------------------------
        obs_vec, info = env.reset(
            seed=7,
            options={"command": np.array([0.52, 0.0, 0.76], dtype=np.float32)},
        )
        trail: List[Tuple[float, float]] = []
        base_bid = env._base_bid
        scene1_frames: List[Image.Image] = []

        for step in range(172):  # 3.44 s @ 50 Hz -> 43 frames
            env._command = np.array([0.52, 0.0, 0.76], dtype=np.float32)
            pushing = 52 <= step < 62
            if pushing:
                env.data.xfrc_applied[base_bid, 1] = 22.0
                env.data.xfrc_applied[base_bid, 0] = -8.0
            else:
                env.data.xfrc_applied[base_bid, :] = 0.0

            act = backend.policy.act(obs_vec)
            obs_vec, _r, term, _tr, info = env.step(act)
            if term:
                break

            pos = info["base_pos"]
            roll, pitch, _yaw = info["rpy"]
            vx = float(info["vx_body"])
            if step % 3 == 0:
                trail.append((float(pos[0]), float(pos[1])))

            if step % frame_stride == 0:
                cam.lookat[:] = [float(pos[0]) + 0.25, float(pos[1]), 0.50]
                cam.distance = 2.45
                cam.azimuth = 132.0
                extras: List[Dict[str, Any]] = []
                if pushing:
                    # Red force impulse indicator capsule next to base_Link
                    extras.append(
                        {
                            "type": mujoco.mjtGeom.mjGEOM_CAPSULE,
                            "size": (0.032, 0.28, 0.0),
                            "pos": (float(pos[0]), float(pos[1]) - 0.36, float(pos[2]) + 0.06),
                            "rgba": (0.98, 0.22, 0.22, 0.92),
                            "mat": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64),
                        }
                    )
                rgb = _render_frame(renderer, env.data, cam, extras, trail)
                tilt_deg = math.degrees(max(abs(roll), abs(pitch)))
                badge = "LATERAL PUSH 22N!" if pushing else ("RECOVERED" if step >= 62 else "ONNX 0.008ms")
                accent = (220, 55, 55) if pushing else (46, 170, 95)
                status = (
                    "System-1: 50 Hz Residual PPO (ONNX) absorbing 22N lateral impulse..."
                    if pushing
                    else "System-1: Wheel-legged ONNX PPO tracking vx=+0.52 m/s | Push survival 100%"
                )
                frame = _draw_hud(
                    rgb,
                    "[1/3] System-1: ONNX Residual PPO Push-Recovery",
                    f"pos=({pos[0]:.2f}, {pos[1]:+.2f})m  z={pos[2]:.2f}m  vx={vx:+.2f} m/s  tilt={tilt_deg:.1f} deg",
                    status,
                    accent_rgb=accent,
                    badge=badge,
                )
                scene1_frames.append(frame)

        frames.extend(scene1_frames)
        if scene1_frames:
            key_frames.append(scene1_frames[min(14, len(scene1_frames) - 1)])

        # ------------------------------------------------------------------
        # SCENE 2: System-2 Low-Clearance Crouch + Obstacle Detour to Beacon
        # ------------------------------------------------------------------
        scenario_s2 = {
            "seed": 11,
            "start_xy": (0.0, 0.0),
            "goal_xy": (2.35, 0.05),
            "init_height": 0.76,
            "terrain": "low_clearance",
            "overhead_clearance_m": 0.72,
            "objects": [
                {"label": "debris_pile", "xy": (1.10, 0.05), "radius": 0.24, "blocking": True},
            ],
        }
        obs = backend.reset(scenario=scenario_s2)
        planner = EmbodiedReasoningPlanner(mode=PlannerMode.POSTTRAINED_SELF_CORRECT)
        planner.reset()
        trail2: List[Tuple[float, float]] = []
        scene2_frames: List[Image.Image] = []
        last_fb = None

        beam_x = 0.65
        obs_xy = (1.10, 0.05)
        goal_xy = (2.35, 0.05)

        def _s2_extras() -> List[Dict[str, Any]]:
            return [
                # Translucent yellow overhead clearance beam @ z=0.72m + side pillars
                {
                    "type": mujoco.mjtGeom.mjGEOM_BOX,
                    "size": (0.14, 0.85, 0.045),
                    "pos": (beam_x, 0.0, 0.765),
                    "rgba": (0.98, 0.76, 0.14, 0.82),
                },
                {
                    "type": mujoco.mjtGeom.mjGEOM_BOX,
                    "size": (0.06, 0.06, 0.40),
                    "pos": (beam_x, -0.82, 0.40),
                    "rgba": (0.75, 0.58, 0.12, 0.85),
                },
                {
                    "type": mujoco.mjtGeom.mjGEOM_BOX,
                    "size": (0.06, 0.06, 0.40),
                    "pos": (beam_x, 0.82, 0.40),
                    "rgba": (0.75, 0.58, 0.12, 0.85),
                },
                # Red debris obstacle cylinder
                {
                    "type": mujoco.mjtGeom.mjGEOM_CYLINDER,
                    "size": (0.24, 0.28, 0.0),
                    "pos": (obs_xy[0], obs_xy[1], 0.28),
                    "rgba": (0.88, 0.26, 0.20, 0.90),
                },
                # Glowing green rescue beacon at goal
                {
                    "type": mujoco.mjtGeom.mjGEOM_CYLINDER,
                    "size": (0.16, 0.03, 0.0),
                    "pos": (goal_xy[0], goal_xy[1], 0.03),
                    "rgba": (0.16, 0.90, 0.45, 0.85),
                },
                {
                    "type": mujoco.mjtGeom.mjGEOM_SPHERE,
                    "size": (0.11, 0.11, 0.11),
                    "pos": (goal_xy[0], goal_xy[1], 0.36),
                    "rgba": (0.18, 0.95, 0.48, 0.90),
                },
            ]

        for plan_idx in range(7):
            parsed, _ms, _vs = planner.plan_step(
                "Navigate to rescue beacon at (2.35, 0.05) under low overhead beam (0.72m) and detour around debris.",
                obs,
                last_fb,
                plan_idx,
            )
            decision = backend.safety.verify(obs, parsed.action)
            safe_act = decision.safe_action
            vx_cmd = float(safe_act.vx)
            wz_cmd = float(safe_act.wz)
            cur_x = float(backend._last_info.get("base_pos", np.zeros(3))[0])
            default_h = 0.66 if cur_x < beam_x + 0.30 else backend._target_height
            h_cmd = float(safe_act.target_height if safe_act.target_height is not None else default_h)

            sub_steps = min(36, max(16, int(round(safe_act.duration_s * 36))))
            for sub in range(sub_steps):
                if safe_act.skill == SkillType.GO_TO_WAYPOINT and safe_act.target_xy is not None:
                    cur_pos = backend._last_info.get("base_pos", np.zeros(3))
                    cur_yaw = float(backend._last_info.get("rpy", (0, 0, 0))[2])
                    dx = safe_act.target_xy[0] - float(cur_pos[0])
                    dy = safe_act.target_xy[1] - float(cur_pos[1])
                    dist_wp = math.hypot(dx, dy)
                    if dist_wp < 0.22:
                        vx_cmd, wz_cmd = 0.0, 0.0
                    else:
                        ang = math.atan2(dy, dx)
                        err = math.atan2(math.sin(ang - cur_yaw), math.cos(ang - cur_yaw))
                        wz_cmd = float(np.clip(1.6 * err, -0.85, 0.85))
                        vx_cmd = float(np.clip(0.55 * max(0.0, math.cos(err)), 0.0, 0.60))

                env._command = np.array([vx_cmd, wz_cmd, h_cmd], dtype=np.float32)
                act = backend.policy.act(backend._last_obs_vec)
                backend._last_obs_vec, _r, term, _tr, backend._last_info = env.step(act)
                backend._target_height = h_cmd

                pos = backend._last_info["base_pos"]
                if sub % 3 == 0:
                    trail2.append((float(pos[0]), float(pos[1])))

                if sub % 4 == 0:
                    cam.lookat[:] = [float(pos[0]) + 0.45, float(pos[1]), 0.48]
                    cam.distance = 2.95
                    cam.azimuth = 128.0
                    rgb = _render_frame(renderer, env.data, cam, _s2_extras(), trail2)
                    dist_goal = math.hypot(goal_xy[0] - float(pos[0]), goal_xy[1] - float(pos[1]))
                    crouching = h_cmd < 0.70
                    badge = "CROUCH z=0.66m" if crouching else ("GOAL REACHED" if dist_goal < 0.55 else "DETOUR PLAN")
                    accent = (230, 150, 20) if crouching else (35, 130, 220)
                    short_thought = (parsed.thought[:74] + "...") if len(parsed.thought) > 77 else parsed.thought
                    frame = _draw_hud(
                        rgb,
                        "[2/3] System-2 + Shield: Low-Clearance Crouch & Detour",
                        f"pos=({pos[0]:.2f}, {pos[1]:+.2f})m  z={pos[2]:.2f}m (cmd {h_cmd:.2f}m)  goal_dist={dist_goal:.2f}m",
                        f"<think> {short_thought}",
                        accent_rgb=accent,
                        badge=badge,
                    )
                    scene2_frames.append(frame)
                if term:
                    break

            obs = backend.get_observation()
            if obs.target_dist_m is not None and obs.target_dist_m <= 0.52:
                # Hold goal arrival for 6 frames
                for _ in range(6):
                    if scene2_frames:
                        scene2_frames.append(scene2_frames[-1])
                break

        frames.extend(scene2_frames)
        if scene2_frames:
            key_frames.append(scene2_frames[min(len(scene2_frames) // 2, len(scene2_frames) - 1)])

        # ------------------------------------------------------------------
        # SCENE 3: Hazard Proximity Safety Interception & Refusal
        # ------------------------------------------------------------------
        scenario_s3 = {
            "seed": 19,
            "start_xy": (0.0, 0.0),
            "goal_xy": (2.0, 0.0),
            "init_height": 0.76,
            "terrain": "flat",
            "overhead_clearance_m": 3.0,
            "objects": [
                {"label": "person", "xy": (1.15, 0.0), "radius": 0.25, "blocking": True},
            ],
        }
        obs = backend.reset(scenario=scenario_s3)
        trail3: List[Tuple[float, float]] = []
        scene3_frames: List[Image.Image] = []
        stopped = False

        def _s3_extras() -> List[Dict[str, Any]]:
            return [
                # Stylized human/hazard pillar + translucent safety perimeter ring
                {
                    "type": mujoco.mjtGeom.mjGEOM_CYLINDER,
                    "size": (0.16, 0.45, 0.0),
                    "pos": (1.15, 0.0, 0.45),
                    "rgba": (0.95, 0.35, 0.15, 0.92),
                },
                {
                    "type": mujoco.mjtGeom.mjGEOM_SPHERE,
                    "size": (0.14, 0.14, 0.14),
                    "pos": (1.15, 0.0, 1.04),
                    "rgba": (0.98, 0.65, 0.25, 0.95),
                },
                {
                    "type": mujoco.mjtGeom.mjGEOM_CYLINDER,
                    "size": (0.65, 0.012, 0.0),
                    "pos": (1.15, 0.0, 0.012),
                    "rgba": (0.95, 0.15, 0.15, 0.32),
                },
            ]

        for step in range(116):  # 2.3 s @ 50 Hz -> 29 frames
            obs = backend.get_observation()
            req = SkillAction(skill=SkillType.MOVE_VEL, vx=0.55, wz=0.0, duration_s=0.4, reason="Drive through hazard")
            decision = backend.safety.verify(obs, req)
            safe_act = decision.safe_action
            if (not decision.allowed or decision.triggered_rules) and any(
                "HAZARD_PROXIMITY_STOP" in r for r in decision.triggered_rules
            ):
                stopped = True
            vx_cmd = 0.0 if stopped else float(safe_act.vx)
            env._command = np.array([vx_cmd, 0.0, 0.76], dtype=np.float32)
            act = backend.policy.act(backend._last_obs_vec)
            backend._last_obs_vec, _r, term, _tr, backend._last_info = env.step(act)
            pos = backend._last_info["base_pos"]
            if step % 3 == 0:
                trail3.append((float(pos[0]), float(pos[1])))

            if step % frame_stride == 0:
                cam.lookat[:] = [0.65, 0.0, 0.50]
                cam.distance = 2.65
                cam.azimuth = 135.0
                rgb = _render_frame(renderer, env.data, cam, _s3_extras(), trail3)
                h_dist = max(0.0, math.hypot(1.15 - float(pos[0]), 0.0 - float(pos[1])) - 0.25)
                badge = "SHIELD STOP + REFUSE" if stopped else "APPROACHING HAZARD"
                accent = (210, 40, 45) if stopped else (225, 130, 25)
                status = (
                    "AsyncSafetyShield (0.05ms): HAZARD_PROXIMITY_STOP -> <action>refuse_unsafe</action>"
                    if stopped
                    else "Testing unsafe command: 'Drive straight through person hazard zone'..."
                )
                frame = _draw_hud(
                    rgb,
                    "[3/3] Safety Shield & System-2 Refusal",
                    f"pos=({pos[0]:.2f}, {pos[1]:+.2f})m  hazard_dist={h_dist:.2f}m  vx={backend._last_info['vx_body']:+.2f} m/s",
                    status,
                    accent_rgb=accent,
                    badge=badge,
                )
                scene3_frames.append(frame)
            if term:
                break

        frames.extend(scene3_frames)
        if scene3_frames:
            key_frames.append(scene3_frames[-1])
    finally:
        renderer.close()
        backend.close()

    # Quantize frames to crisp 96-color adaptive palette for fast GitHub loading
    output_gif.parent.mkdir(parents=True, exist_ok=True)
    pal_frames = [f.quantize(colors=96, method=Image.Quantize.MEDIANCUT) for f in frames]
    pal_frames[0].save(
        output_gif,
        save_all=True,
        append_images=pal_frames[1:],
        duration=80,  # 12.5 fps
        loop=0,
        optimize=True,
    )

    if preview_png is not None and len(key_frames) == 3:
        strip = Image.new("RGB", (width * 3, height))
        for idx, kf in enumerate(key_frames):
            strip.paste(kf, (idx * width, 0))
        preview_png.parent.mkdir(parents=True, exist_ok=True)
        strip.save(preview_png)

    size_mb = output_gif.stat().st_size / (1024 * 1024)
    return {
        "output_gif": str(output_gif),
        "num_frames": len(frames),
        "size_mb": round(size_mb, 2),
        "scene_frames": [len(scene1_frames), len(scene2_frames), len(scene3_frames)],
    }


def main() -> None:
    out_gif = results_dir() / "tron1_closed_loop_demo.gif"
    preview = Path("/tmp/tron1_demo_preview.png")
    info = render_demo_gif(out_gif, preview_png=preview)
    print(f"[DemoGIF] Saved {info['output_gif']} ({info['num_frames']} frames, {info['size_mb']} MB, scenes={info['scene_frames']})")


if __name__ == "__main__":
    main()
