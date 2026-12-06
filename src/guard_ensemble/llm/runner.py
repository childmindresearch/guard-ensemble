from __future__ import annotations

import atexit
import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, Any

import structlog

from guard_ensemble.llm.catalog import Model
from guard_ensemble.util import PACKAGE_DIR

logger = structlog.stdlib.get_logger()

LOG_DIR = PACKAGE_DIR / "logs"
PIDFILE = Path("/tmp/guard-ensemble-worker.pid")
WORKER_LOG = os.environ.get("GUARD_ENSEMBLE_WORKER_LOG", "file")

_proc: subprocess.Popen | None = globals().get("_proc")
_model: str | None = globals().get("_model")
_log: IO | None = globals().get("_log")


class WorkerError(RuntimeError): ...


def current() -> str | None:
    if _proc is not None and _proc.poll() is None:
        return _model
    return None


def load(model: Model) -> None:
    global _proc, _model, _log
    if current() == model:
        return
    stop()
    _kill_stale()

    env = os.environ.copy()
    if WORKER_LOG == "stderr":
        _log = None
        env["TQDM_DISABLE"] = "1"
    else:
        LOG_DIR.mkdir(exist_ok=True)
        _log = open(LOG_DIR / f"{model}.log", "w")  # noqa: SIM115
    _proc = subprocess.Popen(
        [sys.executable, "-m", "guard_ensemble.llm.worker", model],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=_log,
        env=env,
        text=True,
        start_new_session=True,
    )
    _model = model
    PIDFILE.write_text(str(_proc.pid))
    started = time.monotonic()
    logger.info("MODEL_LOADING", message="Starting model worker", model=model)
    try:
        _recv()
    except BaseException:
        stop()
        raise
    logger.info(
        "MODEL_LOADED",
        message="Model worker ready",
        model=model,
        duration_s=time.monotonic() - started,
    )


def chat(
    model: Model,
    conversations: list,
    chat_template_kwargs: dict | None = None,
    timeout: float | None = None,
    **sampling,
) -> list[list[Any]]:
    extra = (
        {"chat_template_kwargs": chat_template_kwargs} if chat_template_kwargs else {}
    )
    return _request(model, "chat", conversations, sampling, extra, timeout)


def generate(
    model: Model,
    prompts: list[str],
    timeout: float | None = None,
    **sampling,
) -> list[list[Any]]:
    return _request(model, "generate", prompts, sampling, timeout=timeout)


def stop(grace: float = 15.0) -> None:
    global _proc, _model, _log
    proc, log = _proc, _log
    _proc = _model = _log = None
    if proc is not None:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            pass
        _kill_group(proc.pid, reap=proc)
    if log is not None:
        log.close()
    PIDFILE.unlink(missing_ok=True)


atexit.register(stop)


# Internal Methods -------------------------------------------------------------


def _request(
    model: Model,
    mode: str,
    inputs: list,
    sampling: dict,
    extra: dict | None = None,
    timeout: float | None = None,
) -> list[list[Any]]:
    load(model)
    _, stdin, _ = _pipes()
    try:
        req = {
            "mode": mode,
            "inputs": list(inputs),
            "sampling": sampling,
            **(extra or {}),
        }
        stdin.write(json.dumps(req) + "\n")
        stdin.flush()
        return _recv(timeout)["result"]
    except WorkerError:
        raise
    except BaseException:
        stop()
        raise


def _pipes() -> tuple[subprocess.Popen, IO[str], IO[str]]:
    proc = _proc
    if proc is None or proc.stdin is None or proc.stdout is None:
        raise RuntimeError("no worker running; call load() first")
    return proc, proc.stdin, proc.stdout


def _recv(timeout: float | None = None, poll: float = 2.0) -> dict:
    proc, _, stdout = _pipes()
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        ready, _, _ = select.select([stdout], [], [], poll)
        if ready:
            break
        if proc.poll() is not None:
            break
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError(
                f"{_model} failed: worker unresponsive after {timeout}s:\n{_tail()}"
            )
    line = stdout.readline()
    if not line:
        rc = proc.wait()
        raise RuntimeError(f"{_model} failed: worker exited with code {rc}:\n{_tail()}")
    msg = json.loads(line)
    if not msg["ok"]:
        raise WorkerError(msg["error"])
    return msg


def _kill_stale() -> None:
    try:
        pid = int(PIDFILE.read_text())
    except OSError, ValueError:
        return
    _kill_group(pid)
    PIDFILE.unlink(missing_ok=True)


def _kill_group(
    pgid: int, reap: subprocess.Popen | None = None, grace: float = 10.0
) -> None:
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if reap is not None:
            reap.poll()
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.2)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if reap is not None:
        reap.wait()


def _tail(lines: int = 30) -> str:
    if _model is None:
        return ""
    if WORKER_LOG == "stderr":
        return "(worker output was streamed to stderr; see the log stream above)"
    try:
        return "\n".join((LOG_DIR / f"{_model}.log").read_text().splitlines()[-lines:])
    except OSError:
        return ""
