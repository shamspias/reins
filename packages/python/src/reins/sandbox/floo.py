"""The Floo sandbox — a remote, production-tier backend.

Runs the same child runtime as the subprocess and Docker tiers inside an
isolated Floo sandbox (a micro-VM that attaches while a command runs), via
the optional ``floo-sandbox`` SDK (``pip install floo-sandbox``; the import
is lazy so the core never requires it). The SDK reads ``FLOO_API_KEY`` from
the environment (plus ``FLOO_ORG_ID`` when the key belongs to a person
rather than one org). Network access is blocked, mirroring
:class:`~reins.sandbox.DockerSandbox`, and every capability call still
crosses back into the harness gate chain (§2.2) — the sandbox isolates
*computation*, never *authority*.

One sandbox is created per program run and terminated when the run ends,
so no state (files, env, processes) carries between programs.
"""

from __future__ import annotations

import importlib
import math
import os
import subprocess
from collections.abc import Iterator
from typing import Any, cast

from reins.errors import SandboxError
from reins.sandbox.runtime import (
    CHILD_RUNNER,
    DEFAULT_TIMEOUT,
    BridgeCall,
    SandboxOutcome,
    drive,
)

DEFAULT_APP_NAME = "reins"
# Remote sandbox start-up (micro-VM attach) is slower than a local process
# or container; give it headroom beyond the program's own budget, as the
# Docker tier does, but more of it.
_STARTUP_HEADROOM = 60.0


class FlooSandbox:
    """A :class:`~reins.sandbox.Sandbox` running programs in a Floo sandbox.

    ``sdk`` is injectable for tests (a fake ``floo_sandbox`` module); when
    omitted the real package is imported lazily and ``FLOO_API_KEY`` must
    be set in the environment.
    """

    def __init__(self, app_name: str = DEFAULT_APP_NAME, sdk: Any | None = None) -> None:
        if sdk is None:
            try:
                sdk = importlib.import_module("floo_sandbox")
            except ModuleNotFoundError as exc:
                raise SandboxError(
                    "the 'floo-sandbox' package is required for FlooSandbox",
                    hint="install it with: pip install floo-sandbox",
                ) from exc
            if not os.environ.get("FLOO_API_KEY"):
                raise SandboxError(
                    "FLOO_API_KEY is not set",
                    hint="set FLOO_API_KEY to a Floo API key (and FLOO_ORG_ID "
                    "when the key belongs to a person, not one org)",
                )
        self._app_name = app_name
        self._sdk = sdk
        self._app: Any | None = None

    def run(
        self,
        program: str,
        capabilities: list[str],
        call: BridgeCall,
        *,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> SandboxOutcome:
        if self._app is None:
            self._app = self._sdk.App.lookup(self._app_name, create_if_missing=True)
        # The sandbox/exec lifetime outlasts drive()'s timer by a margin so
        # a runaway program is reported as a timeout by drive(), not as an
        # unexpected exit when the platform reaps it first.
        lifetime = math.ceil(timeout + _STARTUP_HEADROOM) + 30
        sandbox = self._sdk.Sandbox.create(
            app=self._app,
            image=self._sdk.Image.debian_slim(),
            block_network=True,
            timeout=lifetime,
        )
        try:
            proc = sandbox.exec(
                "python3",
                "-I",
                "-c",
                CHILD_RUNNER,
                bufsize=1,  # line-buffered stdout: the RPC channel is line-delimited
                timeout=lifetime,
            )
            return drive(
                cast("subprocess.Popen[str]", _ProcessAdapter(sandbox, proc)),
                program,
                capabilities,
                call,
                timeout=timeout + _STARTUP_HEADROOM,
            )
        finally:
            # drive() already terminates via the adapter; this covers the
            # exec() itself failing before drive() takes ownership.
            _terminate(sandbox)


def _terminate(sandbox: Any) -> None:
    try:
        sandbox.terminate()
    except Exception:
        pass


class _Stdin:
    """The write half of the RPC channel: queue, then drain to send."""

    def __init__(self, proc: Any) -> None:
        self._proc = proc

    def write(self, data: str) -> int:
        self._proc.stdin.write(data)
        return len(data)

    def flush(self) -> None:
        self._proc.stdin.drain()


class _Stdout:
    """The read half of the RPC channel: one line per ``readline()``."""

    def __init__(self, proc: Any) -> None:
        self._lines: Iterator[str] = iter(proc.stdout)

    def readline(self) -> str:
        return next(self._lines, "")


class _ProcessAdapter:
    """Adapt a Floo ``ContainerProcess`` to the shape :func:`drive` drives.

    ``drive`` speaks to a ``subprocess.Popen`` (text stdin/stdout, ``kill``,
    ``wait``); this gives it the same surface over the SDK process, with
    ``kill`` terminating the whole sandbox so no machine is left running.
    """

    def __init__(self, sandbox: Any, proc: Any) -> None:
        self._sandbox = sandbox
        self._proc = proc
        self.stdin = _Stdin(proc)
        self.stdout = _Stdout(proc)

    def kill(self) -> None:
        _terminate(self._sandbox)

    def wait(self) -> int:
        try:
            return int(self._proc.wait())
        except Exception:
            return -1
