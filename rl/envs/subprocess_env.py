"""Subprocess-isolated Habitat environment wrapper.

habitat-sim 0.2.x keeps one global EGL/GL context per OS process.
Creating more than one habitat.Env in the same process causes:
    GL::Context::current(): no current context  (+ SIGABRT / core dump)

SubprocessNavEnv solves this by running each NavRLEnv in a dedicated
child process (spawned via forkserver so CUDA is not inherited) and
proxying reset()/step()/close() calls through multiprocessing Pipes.

Usage (mirrors NavRLEnv API exactly):
    env = SubprocessNavEnv(factory_fn)   # factory_fn returns a NavRLEnv
    obs = env.reset()
    obs, reward, done, info = env.step(action)
    env.close()

    env.episode_id          – forwarded from worker
    env.target_object_name  – forwarded from worker
"""

from __future__ import annotations

import os
import multiprocessing as mp
import traceback
from typing import Any, Callable, Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Commands sent through the pipe (parent → child)
# ---------------------------------------------------------------------------
_CMD_RESET  = "reset"
_CMD_STEP   = "step"
_CMD_CLOSE  = "close"
_CMD_ATTR   = "attr"      # read a named attribute
_CMD_CALL   = "call"      # call a method by name


def _worker(conn, factory_fn: Callable, gpu_device_id: int):
    """Child-process worker.  Runs one NavRLEnv, services commands from pipe.

    Parameters
    ----------
    conn :
        Child end of a multiprocessing.Pipe (duplex).
    factory_fn :
        Callable that returns a configured NavRLEnv.
    gpu_device_id : int
        Physical GPU index for EGL / habitat-sim rendering.
    """
    # Set EGL device for this process before importing habitat.
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["EGL_VISIBLE_DEVICES"] = str(gpu_device_id)
    os.environ.pop("DISPLAY", None)

    try:
        env = factory_fn()
    except Exception as exc:
        conn.send(("error", traceback.format_exc()))
        conn.close()
        return

    conn.send(("ready", None))

    while True:
        try:
            cmd, *args = conn.recv()
        except EOFError:
            break

        if cmd == _CMD_RESET:
            try:
                obs = env.reset()
                conn.send(("ok", obs))
            except Exception:
                conn.send(("error", traceback.format_exc()))

        elif cmd == _CMD_STEP:
            action = args[0]
            try:
                result = env.step(action)
                conn.send(("ok", result))
            except Exception:
                conn.send(("error", traceback.format_exc()))

        elif cmd == _CMD_ATTR:
            attr_name = args[0]
            try:
                val = getattr(env, attr_name, None)
                conn.send(("ok", val))
            except Exception:
                conn.send(("error", traceback.format_exc()))

        elif cmd == _CMD_CALL:
            method_name, args, kwargs = args[0], args[1], args[2]
            try:
                fn = getattr(env, method_name)
                result = fn(*args, **kwargs)
                conn.send(("ok", result))
            except Exception:
                conn.send(("error", traceback.format_exc()))

        elif cmd == _CMD_CLOSE:
            try:
                env.close()
            except Exception:
                pass
            conn.send(("ok", None))
            break

    conn.close()


class SubprocessNavEnv:
    """Drop-in replacement for NavRLEnv that runs in a child process.

    Parameters
    ----------
    factory_fn :
        A zero-argument callable that constructs and returns a NavRLEnv.
        It will be called inside the child process.
    gpu_device_id : int
        GPU index passed to EGL / habitat-sim for rendering in the child.
        Each SubprocessNavEnv instance should get a unique GPU index to
        avoid EGL context conflicts.
    """

    def __init__(self, factory_fn: Callable, gpu_device_id: int = 0):
        ctx = mp.get_context("forkserver")  # forkserver avoids CUDA inheritance
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        self._conn = parent_conn
        self._proc = ctx.Process(
            target=_worker,
            args=(child_conn, factory_fn, gpu_device_id),
            daemon=True,
        )
        self._proc.start()
        child_conn.close()  # parent no longer needs child end

        # Wait for the worker to finish initializing.
        status, payload = self._conn.recv()
        if status == "error":
            self._proc.terminate()
            raise RuntimeError(f"SubprocessNavEnv worker failed to start:\n{payload}")

        # Cache passthrough attributes.
        self.episode_id: Optional[str] = None
        self._episode_id: Optional[str] = None   # alias used by trainer
        self._scene_id: Optional[str] = None
        self.target_object_name: Optional[str] = None

    # ------------------------------------------------------------------
    def reset(self) -> Dict[str, Any]:
        self._conn.send((_CMD_RESET,))
        status, payload = self._conn.recv()
        if status == "error":
            raise RuntimeError(f"reset() failed in worker:\n{payload}")
        obs = payload
        # Refresh forwarded attributes after reset.
        ep_id = self._get_attr("_episode_id")
        scene_id = self._get_attr("_scene_id")
        self.episode_id         = ep_id
        self._episode_id        = ep_id   # alias used by trainer
        self._scene_id          = scene_id
        self.target_object_name = self._get_attr("target_object_name")
        return obs

    def step(self, action: int) -> Tuple[Dict, float, bool, Dict]:
        self._conn.send((_CMD_STEP, action))
        status, payload = self._conn.recv()
        if status == "error":
            raise RuntimeError(f"step() failed in worker:\n{payload}")
        return payload

    def close(self):
        if self._conn.closed:
            return
        try:
            self._conn.send((_CMD_CLOSE,))
            self._conn.recv()
        except Exception:
            pass
        self._conn.close()
        self._proc.join(timeout=10)
        if self._proc.is_alive():
            self._proc.terminate()

    def __del__(self):
        self.close()

    # ------------------------------------------------------------------
    def _get_attr(self, name: str) -> Any:
        """Fetch a named attribute from the worker env."""
        if self._conn.closed:
            return None
        try:
            self._conn.send((_CMD_ATTR, name))
            status, payload = self._conn.recv()
            if status == "ok":
                return payload
        except Exception:
            pass
        return None

    def _call_method(self, name: str, *args, **kwargs) -> Any:
        """Call a method on the worker env and return its result."""
        if self._conn.closed:
            return None
        try:
            self._conn.send((_CMD_CALL, name, args, kwargs))
            status, payload = self._conn.recv()
            if status == "error":
                raise RuntimeError(f"{name}() failed in worker:\n{payload}")
            return payload
        except Exception as exc:
            raise RuntimeError(f"_call_method({name}) failed: {exc}") from exc

    # Convenience proxies for methods used by the trainer -----------------

    def start_recording(self, *args, **kwargs):
        return self._call_method("start_recording", *args, **kwargs)

    def stop_recording(self, *args, **kwargs):
        return self._call_method("stop_recording", *args, **kwargs)

    def set_global_step(self, step: int):
        return self._call_method("set_global_step", step)
