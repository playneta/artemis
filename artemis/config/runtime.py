# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Runtime state coordination, temporary file lifecycles, and IPC synchronization."""

from contextlib import contextmanager
import hashlib
import ipaddress
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Iterator

from artemis.config.constants import (
    ENV_ANTIGRAVITY_LS_ADDRESS,
    ENV_ARTEMIS_IPC_PORT,
    IPC_PORT_FILENAME,
)
from artemis.config.daemon import get_daemon_port
from artemis.config.paths import (
    ROOT_DIR,
    get_app_dir,
    get_ipc_port_file,
    get_ls_address_file,
    get_temp_dir,
    is_source_checkout,
)
from artemis.runtime.file_utils import replace_with_retry
from third_party.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[str, threading.RLock] = {}


def _process_lock(path: Path) -> threading.RLock:
    key = str(path.resolve(strict=False))
    with _LOCKS_GUARD:
        return _PROCESS_LOCKS.setdefault(key, threading.RLock())


@contextmanager
def runtime_file_lock(path: Path) -> Iterator[None]:
    """Serialize writers and compare-and-delete operations for one state file.

    POSIX uses ``flock`` and Windows uses a one-byte ``msvcrt`` lock. The
    process-local lock is also required because platform file locks are scoped
    differently across threads and processes.
    """
    scope = str(path.resolve(strict=False)).encode("utf-8")
    scope_hash = hashlib.sha256(scope).hexdigest()[:16]
    lock_path = get_app_dir() / "locks" / f"{path.name.lstrip('.')}-{scope_hash}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    local_lock = _process_lock(lock_path)
    with local_lock, open(lock_path, "a+b") as lock_handle:
        if os.name == "nt":
            import msvcrt

            lock_handle.seek(0, os.SEEK_END)
            if lock_handle.tell() == 0:
                lock_handle.write(b"\0")
                lock_handle.flush()
            lock_handle.seek(0)
            msvcrt.locking(lock_handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock_handle.seek(0)
                msvcrt.locking(lock_handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _atomic_write_text_unlocked(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as temp_file:
            temp_file.write(content)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        replace_with_retry(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def atomic_write_runtime_file(path: Path, content: str) -> None:
    """Atomically publish a scoped runtime-state file under its file lock."""
    with runtime_file_lock(path):
        _atomic_write_text_unlocked(path, content)


def clear_runtime_file(path: Path, *, expected: str | None = None) -> bool:
    """Delete scoped state without racing a writer.

    If ``expected`` is provided, deletion is ownership-checked against the
    complete current content while holding the same per-scope lock as writers.
    """
    with runtime_file_lock(path):
        try:
            if expected is not None and path.read_text(encoding="utf-8").strip() != expected:
                return False
            path.unlink()
            return True
        except FileNotFoundError:
            return False


def _ipc_port_files() -> list[Path]:
    port_file = get_ipc_port_file()
    if get_daemon_port() != 8000:
        return [port_file]
    targets = [get_temp_dir() / "artemis-ipc-port", get_app_dir() / IPC_PORT_FILENAME]
    if is_source_checkout():
        targets.append(ROOT_DIR / IPC_PORT_FILENAME)
    targets.append(port_file)
    return list(dict.fromkeys(targets))


def read_ipc_port() -> int | None:
    """Read the active IPC port, preferring this daemon's scoped publication."""
    for p in _ipc_port_files():
        if p.exists():
            try:
                content = p.read_text(encoding="utf-8").strip()
                if content.isdigit():
                    return int(content)
            except (OSError, ValueError):
                pass

    # A worker may inherit this value from its parent. A current scoped file
    # wins when the inherited value became stale after a daemon restart.
    env_port = os.getenv(ENV_ARTEMIS_IPC_PORT)
    if env_port and env_port.strip().isdigit():
        return int(env_port.strip())

    # Dynamic fallback: check local admin console status endpoint
    try:
        import urllib.request
        import json

        host = os.environ.get("ARTEMIS_DAEMON_HOST", "127.0.0.1")
        try:
            is_loopback = (
                host.casefold() == "localhost" or ipaddress.ip_address(host.strip("[]")).is_loopback
            )
        except ValueError:
            is_loopback = False
        if not is_loopback:
            logger.debug(
                "Skipping IPC discovery through non-loopback daemon host %r; "
                "the IPC server is local-only",
                host,
            )
            return None
        port = get_daemon_port()
        req = urllib.request.Request(
            f"http://{host}:{port}/api/status",
            headers={"User-Agent": "Artemis-IPC-Discovery"},
        )
        with urllib.request.urlopen(req, timeout=0.2) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                ipc_port = data.get("ipc_port")
                if ipc_port and str(ipc_port).isdigit():
                    return int(ipc_port)
    except Exception as exc:
        logger.debug(f"IPC port discovery via admin console status skipped: {exc}", exc_info=True)

    return None


def write_ipc_port(port: int) -> Path:
    """Save active IPC port to environment and temporary synchronization file."""
    os.environ[ENV_ARTEMIS_IPC_PORT] = str(port)
    port_file = get_ipc_port_file()
    for target in _ipc_port_files():
        try:
            atomic_write_runtime_file(target, str(port))
        except Exception as e:
            logger.debug(f"Could not write IPC port to {target}: {e}")
    return port_file


def clear_ipc_port() -> None:
    """Remove IPC port synchronization state from the process and filesystem."""
    owned_port = os.environ.pop(ENV_ARTEMIS_IPC_PORT, None)
    if not owned_port:
        return
    for target in _ipc_port_files():
        try:
            clear_runtime_file(target, expected=owned_port)
        except Exception as e:
            logger.debug(f"Failed to remove IPC port file {target}: {e}")


def read_ls_address() -> str | None:
    """Read the active Language Server address from environment or state file."""
    env_addr = os.getenv(ENV_ANTIGRAVITY_LS_ADDRESS)
    if env_addr and env_addr.strip():
        return env_addr.strip()

    addr_file = get_ls_address_file()
    if addr_file.exists():
        try:
            content = addr_file.read_text(encoding="utf-8").strip()
            if content:
                return content
        except Exception as e:
            logger.warning(f"Failed to read LS address from {addr_file}: {e}")

    return None


def write_ls_address(address: str) -> Path:
    """Save Language Server address to environment and temporary synchronization file."""
    clean_addr = address.strip()
    os.environ[ENV_ANTIGRAVITY_LS_ADDRESS] = clean_addr
    addr_file = get_ls_address_file()
    try:
        addr_file.parent.mkdir(parents=True, exist_ok=True)
        addr_file.write_text(clean_addr, encoding="utf-8")
    except Exception as e:
        logger.warning(f"Failed to write LS address file to {addr_file}: {e}")
    return addr_file


def clear_ls_address() -> None:
    """Remove Language Server address synchronization state file."""
    addr_file = get_ls_address_file()
    if addr_file.exists():
        try:
            addr_file.unlink(missing_ok=True)
        except Exception as e:
            logger.warning(f"Failed to remove LS address file {addr_file}: {e}")


def cleanup_temp_dir(subfolder: str | None = None, max_age_seconds: float | None = None) -> int:
    """Clean up expired temporary runtime files in the central temp directory.

    Args:
        subfolder: Optional subfolder within the temp directory.
        max_age_seconds: Maximum age in seconds before a file is deleted. If None, all files are purged.

    Returns:
        Number of files successfully deleted.
    """
    temp_dir = get_temp_dir(subfolder)
    if not temp_dir.exists():
        return 0

    now = time.time()
    deleted_count = 0

    for file_path in temp_dir.glob("*"):
        if file_path.is_file():
            try:
                if max_age_seconds is None or (now - file_path.stat().st_mtime) > max_age_seconds:
                    file_path.unlink(missing_ok=True)
                    deleted_count += 1
            except Exception as e:
                logger.warning(f"Could not delete temporary file {file_path}: {e}")

    return deleted_count


def init_ls_address() -> None:
    """Automatically write ANTIGRAVITY_LS_ADDRESS to shared synchronization file on startup.

    Allows decoupled background processes to communicate with Jetski.
    """
    ls_addr = os.environ.get(ENV_ANTIGRAVITY_LS_ADDRESS)
    if ls_addr:
        try:
            write_ls_address(ls_addr)
        except Exception as e:
            logger.debug(f"Failed to write LS address on startup: {e}")
