"""Multiprocessing vectorized MuJoCo CPU environment for throughput scaling."""

from __future__ import annotations

import multiprocessing as mp
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tron1_agi.sim.tron1_env import EnvConfig, Tron1LocomotionEnv


def _worker(remote, parent_remote, cfg_dict: Dict[str, Any], seed: int) -> None:
    parent_remote.close()
    env = Tron1LocomotionEnv(EnvConfig(**cfg_dict), seed=seed)
    try:
        while True:
            cmd, payload = remote.recv()
            if cmd == "reset":
                obs, info = env.reset(seed=payload)
                remote.send((obs, info))
            elif cmd == "step":
                obs, reward, term, trunc, info = env.step(payload)
                if term or trunc:
                    obs, _ = env.reset()
                remote.send((obs, reward, term, trunc, info))
            elif cmd == "close":
                remote.close()
                break
            else:
                raise ValueError(f"Unknown command: {cmd}")
    except KeyboardInterrupt:
        pass


class SubprocVecTron1Env:
    """Runs N independent MuJoCo TRON1 environments across CPU worker processes."""

    def __init__(self, num_envs: int, config: Optional[EnvConfig] = None, seed: int = 42) -> None:
        self.num_envs = int(num_envs)
        self.cfg = config or EnvConfig()
        cfg_dict = self.cfg.__dict__.copy()

        ctx = mp.get_context("spawn")
        self._remotes, self._work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)])
        self._processes: List[mp.Process] = []
        for idx, (work_remote, remote) in enumerate(zip(self._work_remotes, self._remotes)):
            proc = ctx.Process(
                target=_worker,
                args=(work_remote, remote, cfg_dict, seed + idx * 101),
                daemon=True,
            )
            proc.start()
            work_remote.close()
            self._processes.append(proc)
        self._closed = False

    def reset(self) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        for idx, remote in enumerate(self._remotes):
            remote.send(("reset", None))
        results = [remote.recv() for remote in self._remotes]
        obs = np.stack([r[0] for r in results], axis=0)
        infos = [r[1] for r in results]
        return obs, infos

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        for remote, act in zip(self._remotes, actions):
            remote.send(("step", act))
        results = [remote.recv() for remote in self._remotes]
        obs = np.stack([r[0] for r in results], axis=0)
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        terms = np.array([r[2] for r in results], dtype=bool)
        truncs = np.array([r[3] for r in results], dtype=bool)
        infos = [r[4] for r in results]
        return obs, rewards, terms, truncs, infos

    def close(self) -> None:
        if self._closed:
            return
        for remote in self._remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for proc in self._processes:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()
        self._closed = True
