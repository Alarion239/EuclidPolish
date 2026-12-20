"""SSH ControlMaster plumbing for the console's FASRC link (System › Connections).

Single responsibility: open an SSH ControlMaster socket to the FASRC
login node using public-key authentication, then reuse the multiplexed
socket for every subsequent command (``run`` / ``stream`` / ``rsync``).
ControlMaster carries many channels over the one socket concurrently, so
commands run in parallel (bounded by ``SSHConfig.max_concurrency``) — a
long transfer or a periodic job-status poll no longer blocks small
interactive tasks. No second connection is needed for parallelism.

There is no interactive auth, no password, no OTP, no Bitwarden. If
your key isn't installed on FASRC the connect will fail with whatever
``ssh`` says (usually ``Permission denied (publickey).``); install your
key once with:

    ssh-copy-id <user>@login.rc.fas.harvard.edu

…and the next ``Connect`` will succeed without ceremony. From outside
Harvard's network FASRC may still ask for a 2FA verification code —
in that case ``ssh`` will prompt on its own terminal; running the
Flask app from a terminal lets you type the code into stdin.

The ``RemoteState`` singleton holds one ``SSHSession`` shared across
Flask requests.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import subprocess
import threading
import time
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, Protocol

from euclid_polish.web import fasrc_config


class SSHRunner(Protocol):
    """What a function needs of a session to run commands on the cluster."""

    def run(self, cmd: str, timeout: int = ...) -> tuple[int, str, str]: ...

    def is_connected(self) -> bool: ...


class SSHWriter(SSHRunner, Protocol):
    """A session that can also write files there."""

    def write_text(self, remote_path: str, content: str, *, executable: bool = ...,
                   timeout: int = ...) -> tuple[int, str, str]: ...


# ---------------------------------------------------------------------------
# SSH ControlMaster session
# ---------------------------------------------------------------------------

@dataclass
class SSHConfig:
    user:            str
    host:            str
    socket:          str = "/tmp/euclid-polish-fasrc.sock"
    control_persist: str = "8h"
    # Max number of commands allowed to run *concurrently* over the one
    # ControlMaster socket. ControlMaster multiplexes many channels at
    # once, so we don't need a second connection to run small tasks while
    # a job is being monitored/transferred — we just stop serialising
    # everything behind one lock. Capped below sshd's default
    # ``MaxSessions`` (10), leaving headroom for a couple of long-lived
    # log streams (which don't consume a permit) and keeping us a good
    # citizen on the shared FASRC login node.
    max_concurrency: int = 6

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}"


class SSHError(RuntimeError):
    pass


def _remote_path_word(path: str) -> str:
    """``path`` as one remote shell word: quoted literally, except that a
    leading ``~/`` becomes ``"$HOME"/`` so it expands on the remote side."""
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


class SSHSession:
    """Owns the ControlMaster socket. Uses public-key auth — first
    ``connect()`` opens the socket, every later call goes through the
    multiplexed channel with no auth at all.
    """

    # ``ssh -O check`` is a 50–500 ms subprocess (worst case 5 s on a
    # hung ControlMaster). Called on every public_status() request and
    # at the top of every other route. Cache its result for a short TTL
    # so a burst of requests (page render + sidebar poll + status route)
    # only fires one check.
    _CONNECTED_TTL_S: float = 2.0

    def __init__(self, cfg: SSHConfig) -> None:
        self.cfg = cfg
        # Bounded-concurrency gate. This used to be a single
        # ``threading.Lock`` that serialised *every* run/rsync, so a long
        # transfer or the periodic training-status poll blocked all other
        # commands — making small interactive tasks feel frozen while a
        # job was being monitored. ControlMaster multiplexes many channels
        # over the one socket, so instead we allow up to
        # ``cfg.max_concurrency`` commands to run at once. BoundedSemaphore
        # (not plain Semaphore) raises on an over-release, surfacing any
        # acquire/release bug instead of silently inflating the limit.
        self._sem = threading.BoundedSemaphore(cfg.max_concurrency)
        # Per-instance is_connected() cache so each SSHSession has its
        # own (test isolation; otherwise a class-level tuple leaks).
        self._connected_cache: tuple[float, bool] = (0.0, False)

    # ----------------------------- status ---------------------------------

    def is_connected(self) -> bool:
        """``ssh -O check`` against the socket; True if the master is alive.

        Result is cached for ``_CONNECTED_TTL_S`` seconds so rapid-fire
        page loads + sidebar polling don't fire one subprocess each.
        """
        now = time.monotonic()
        cached_at, cached_ok = self._connected_cache
        if now - cached_at < self._CONNECTED_TTL_S:
            return cached_ok
        if not os.path.exists(self.cfg.socket):
            self._connected_cache = (now, False)
            return False
        try:
            r = subprocess.run(
                ["ssh", "-S", self.cfg.socket, "-O", "check", self.cfg.target],
                capture_output=True, timeout=5,
            )
            ok = r.returncode == 0
        except subprocess.TimeoutExpired:
            ok = False
        self._connected_cache = (now, ok)
        return ok

    def _invalidate_connection_cache(self) -> None:
        self._connected_cache = (0.0, False)

    def disconnect(self) -> None:
        """Close the master socket cleanly."""
        with contextlib.suppress(subprocess.TimeoutExpired):
            subprocess.run(
                ["ssh", "-S", self.cfg.socket, "-O", "exit", self.cfg.target],
                capture_output=True, timeout=5,
            )
        # Best-effort cleanup if -O exit didn't remove it.
        if os.path.exists(self.cfg.socket):
            with contextlib.suppress(OSError):
                os.unlink(self.cfg.socket)
        # Forget the cached "connected" answer so the next is_connected()
        # call re-probes the (now-missing) socket.
        self._invalidate_connection_cache()

    # ----------------------------- connect --------------------------------

    def connect(self, timeout: int = 30) -> None:
        """Open the ControlMaster session via public-key auth.

        Uses ``ssh -M -f -N``: ``-f`` forks to the background only
        *after* authentication completes, and ``-N`` says "no remote
        command, I just want the master open". The combination means
        the foreground ssh exits 0 exactly when the socket is ready —
        no race with ControlPersist trying to fork after a quick
        remote command, which is why ``ssh -M ... target true`` used
        to return "success" before the socket existed.

        ``BatchMode=yes`` makes ssh fail fast (no prompts) instead of
        hanging if the key isn't installed — the caller gets a clean
        error and we never wait on a stdin that isn't there. From
        outside Harvard's network FASRC may still demand a 2FA prompt
        even with a valid key, and BatchMode=yes will refuse it; in
        that case do the connect once from a Harvard-network session
        (or VPN) so ControlPersist holds the master open.
        """
        if self.is_connected():
            return

        # Make sure no stale socket is lying around from a prior crash.
        if os.path.exists(self.cfg.socket):
            with contextlib.suppress(OSError):
                os.unlink(self.cfg.socket)

        args = [
            "ssh",
            "-M", "-S", self.cfg.socket,
            "-f", "-N",
            "-o", f"ControlPersist={self.cfg.control_persist}",
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new",
            self.cfg.target,
        ]
        try:
            r = subprocess.run(args, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise SSHError(
                f"ssh to {self.cfg.target} timed out after {timeout} s"
            ) from e
        if r.returncode != 0:
            err = (r.stderr.decode("utf-8", errors="replace").strip()
                   or r.stdout.decode("utf-8", errors="replace").strip()
                   or f"ssh exit {r.returncode}")
            # By far the most common failure here is "key not installed
            # on FASRC". Surface the actual ssh message but also hint
            # at the one-shot fix the user can run from any terminal.
            raise SSHError(
                f"{err}\n\nIf this says 'Permission denied (publickey)', "
                f"install your key on FASRC with:\n"
                f"    ssh-copy-id {self.cfg.target}"
            )

        # Sanity-check: did ControlMaster actually persist? With -f -N
        # the socket should exist by the time ssh returns 0; if it
        # doesn't, ControlPersist or a stale socket cleanup raced us.
        # The initial is_connected() call may have cached ``False`` just
        # before this command created the socket, so force the sanity check
        # to probe the newly opened master instead of reusing that answer.
        self._invalidate_connection_cache()
        if not self.is_connected():
            raise SSHError(
                "ssh appeared to succeed but the ControlMaster socket is gone"
            )

    # ----------------------------- exec -----------------------------------

    def run(self, cmd: str, timeout: int = 60,
            binary: bool = False) -> tuple[int, Any, str]:
        """Run a one-shot command via the multiplexed connection.

        Returns (returncode, stdout, stderr). Caller decides how to handle
        non-zero rc — we never raise on shell failure.

        ``binary=True`` returns stdout as raw bytes (no UTF-8 decode) for
        callers that need to ferry binary blobs (tarballs, etc.) over
        the multiplexed link. stderr is always decoded as UTF-8 since
        SLURM / SSH error messages are text.
        """
        if not self.is_connected():
            raise SSHError("not connected")
        with self._sem:
            r = subprocess.run(
                ["ssh", "-S", self.cfg.socket, self.cfg.target, cmd],
                capture_output=True, timeout=timeout,
            )
        stdout = r.stdout if binary else r.stdout.decode("utf-8", errors="replace")
        return (r.returncode, stdout,
                r.stderr.decode("utf-8", errors="replace"))

    def stream(self, cmd: str) -> Generator[str, None, None]:
        """Yield stdout lines from ``cmd`` as they arrive (for ``tail -f``).

        The caller is responsible for terminating the generator. Closing it
        SIGTERMs the *local* ``ssh`` client, which closes the channel; there
        is no pty, so the remote process gets no SIGHUP and only stops at
        its next write (SIGPIPE). A remote command that can stay silent for
        long must watch the channel itself (see the heartbeat of
        :mod:`euclid_polish.web.cluster.env_update`).

        Deliberately does **not** acquire the concurrency semaphore: a
        log stream is long-lived (often open for the whole job) and would
        otherwise tie up a permit for minutes/hours. It opens its own
        multiplexed channel; ``max_concurrency`` is sized to leave room
        for a couple of these alongside the permit-taking run/rsync calls.
        """
        if not self.is_connected():
            raise SSHError("not connected")
        proc = subprocess.Popen(
            ["ssh", "-S", self.cfg.socket, self.cfg.target, cmd],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                yield line.rstrip("\n")
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()

    def write_text(
        self,
        remote_path: str,
        content: str,
        *,
        executable: bool = False,
        private: bool = False,
        timeout: int = 60,
    ) -> tuple[int, str, str]:
        """Write text remotely through stdin, not the SSH command packet.

        Generated SLURM scripts embed frozen population-fit JSON and can be
        tens of kilobytes.  Putting that body inside the ControlMaster command
        can exceed the mux request size (``mm_send_fd: Message too long``).
        The remote command stays tiny here; the body streams through stdin and
        is atomically renamed into place only after a complete transfer.

        The body never appears in a command line (neither the local ``ssh``
        argv nor the remote shell's), which is how secrets reach FASRC:
        ``private=True`` makes the file owner-only (mode 600, 700 when
        ``executable``) from the moment it is created. A leading ``~/`` in
        ``remote_path`` resolves to the remote ``$HOME``.
        """
        if not self.is_connected():
            raise SSHError("not connected")
        target = _remote_path_word(remote_path)
        temporary = _remote_path_word(remote_path + ".tmp")
        start = ""
        finish = f"chmod +x {temporary} && " if executable else ""
        if private:
            # umask 077 creates the temporary owner-only; a stale one left by
            # an interrupted write is removed first so it cannot keep looser
            # bits while the secret streams in.
            start = f"umask 077 && rm -f {temporary} && "
            finish = f"chmod {700 if executable else 600} {temporary} && "
        cmd = f"{start}cat > {temporary} && {finish}mv {temporary} {target}"
        with self._sem:
            result = subprocess.run(
                ["ssh", "-S", self.cfg.socket, self.cfg.target, cmd],
                input=content.encode("utf-8"),
                capture_output=True,
                timeout=timeout,
            )
        return (
            result.returncode,
            result.stdout.decode("utf-8", errors="replace"),
            result.stderr.decode("utf-8", errors="replace"),
        )

    # ----------------------------- file xfer ------------------------------

    def rsync_pull(self, remote_path: str, local_dir: str,
                   extra_args: list[str] | None = None,
                   timeout: int = 600) -> tuple[int, str, str]:
        """Mirror ``remote_path`` → ``local_dir`` via the ControlMaster.

        Uses ``rsync -e "ssh -S <socket>"`` so no fresh auth is needed.
        """
        if not self.is_connected():
            raise SSHError("not connected")
        os.makedirs(local_dir, exist_ok=True)
        ssh_cmd = f"ssh -S {shlex.quote(self.cfg.socket)}"
        args = ["rsync", "-az", "--partial",
                "-e", ssh_cmd,
                *(extra_args or []),
                f"{self.cfg.target}:{remote_path}",
                local_dir.rstrip("/") + "/"]
        with self._sem:
            r = subprocess.run(args, capture_output=True, timeout=timeout)
        return (r.returncode,
                r.stdout.decode("utf-8", errors="replace"),
                r.stderr.decode("utf-8", errors="replace"))

    def rsync_push(self, local_path: str, remote_dir: str,
                   extra_args: list[str] | None = None,
                   timeout: int = 900) -> tuple[int, str, str]:
        """Mirror the *contents* of ``local_path`` → ``remote_dir`` (holylabs).

        The inverse of :meth:`rsync_pull`: pushes a local directory up
        through the ControlMaster (no fresh auth). The remote parent is
        created first (``mkdir -p``) so the very first sync into a clean
        holylabs path works. A trailing slash is forced on the source so
        the directory's contents land *inside* ``remote_dir`` rather than
        nested one level deeper.
        """
        if not self.is_connected():
            raise SSHError("not connected")
        # Create the destination up front — rsync won't mkdir more than the
        # final component, and holylabs may not have the tree yet.
        self.run(f"mkdir -p {shlex.quote(remote_dir)}", timeout=30)
        ssh_cmd = f"ssh -S {shlex.quote(self.cfg.socket)}"
        args = ["rsync", "-az", "--partial",
                "-e", ssh_cmd,
                *(extra_args or []),
                local_path.rstrip("/") + "/",
                f"{self.cfg.target}:{remote_dir.rstrip('/')}/"]
        with self._sem:
            r = subprocess.run(args, capture_output=True, timeout=timeout)
        return (r.returncode,
                r.stdout.decode("utf-8", errors="replace"),
                r.stderr.decode("utf-8", errors="replace"))


# ---------------------------------------------------------------------------
# Process-global state
# ---------------------------------------------------------------------------

class RemoteState:
    """Singleton: one SSH session, shared across Flask requests.

    ``last_error`` explains the current disconnected state: the startup
    auto-connect error or the last failed connect (``None`` after a
    successful connect or a manual disconnect). It is reported by
    ``GET /api/fasrc/status`` (contract C4).
    """

    def __init__(self) -> None:
        self.ssh: SSHSession | None = None
        self.connected_at: float | None = None
        self.last_error: str | None = None

    def public_status(self) -> dict:
        ssh_ok = bool(self.ssh and self.ssh.is_connected())
        return {
            "ssh_connected":  ssh_ok,
            "connected_at":   self.connected_at if ssh_ok else None,
            "socket":         self.ssh.cfg.socket if self.ssh else None,
            "last_error":     self.last_error,
        }

    def disconnect(self) -> None:
        """Close the session and forget why an earlier one failed."""
        if self.ssh is not None:
            self.ssh.disconnect()
        self.ssh = None
        self.connected_at = None
        self.last_error = None


STATE = RemoteState()

_CONNECT_LOCK = threading.Lock()

NO_SSH_USER = "set ssh_user in Settings first"


def connect_from_config() -> SSHSession:
    """Open the shared session from the saved FASRC settings.

    On success the session is installed on :data:`STATE` (``connected_at``
    set, ``last_error`` cleared). On failure ``STATE.ssh`` is cleared,
    ``STATE.last_error`` records the message and :class:`SSHError` is raised
    with it. Callers that must honour the test kill switch
    (``EUCLID_POLISH_DISABLE_AUTO_SSH``) check it before calling.
    """
    cfg = fasrc_config.load()
    if not cfg.ssh_user:
        STATE.ssh = None
        STATE.last_error = NO_SSH_USER
        raise SSHError(NO_SSH_USER)
    session = SSHSession(SSHConfig(
        user=cfg.ssh_user,
        host=cfg.ssh_host,
        socket=cfg.control_socket,
        control_persist=cfg.control_persist,
    ))
    try:
        session.connect()
    except Exception as exc:
        message = str(exc) if isinstance(exc, SSHError) else f"{type(exc).__name__}: {exc}"
        STATE.ssh = None
        STATE.last_error = message
        raise SSHError(message) from exc
    STATE.ssh = session
    STATE.connected_at = time.time()
    STATE.last_error = None
    return session


def ensure_ssh_connected() -> SSHSession:
    """Return the live shared FASRC session, connecting it when necessary."""
    if STATE.ssh is not None and STATE.ssh.is_connected():
        return STATE.ssh

    # Several WebUI actions can notice a dropped ControlMaster together.
    # Only one of them should create the replacement session.
    with _CONNECT_LOCK:
        if STATE.ssh is not None and STATE.ssh.is_connected():
            return STATE.ssh
        return connect_from_config()
