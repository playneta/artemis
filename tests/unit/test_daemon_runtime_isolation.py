"""Regression tests for independent daemon IPC discovery and pause state."""

import json
import os
import socket
import subprocess
import sys
import threading
from unittest.mock import MagicMock, patch

import pytest

from artemis.config import paths, runtime
from artemis.config.daemon import get_daemon_port
from artemis.data_engine.engine import DataEngine


@pytest.fixture
def isolated_runtime(tmp_path, monkeypatch):
    app_dir = tmp_path / "app"
    temp_dir = tmp_path / "temp"
    source_dir = tmp_path / "source"
    for directory in (app_dir, temp_dir, source_dir / "artemis"):
        directory.mkdir(parents=True)
    (source_dir / "pyproject.toml").touch()
    monkeypatch.setenv("ARTEMIS_APP_DIR", str(app_dir))
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8000")
    # Register restoration before production code writes this variable directly.
    monkeypatch.setenv("ARTEMIS_IPC_PORT", "fixture-sentinel")
    monkeypatch.delenv("ARTEMIS_IPC_PORT")
    monkeypatch.delenv("ARTEMIS_DAEMON_HOST", raising=False)
    monkeypatch.setattr(paths, "ROOT_DIR", source_dir)
    monkeypatch.setattr(runtime, "ROOT_DIR", source_dir)
    monkeypatch.setattr(paths.platform.paths, "resolve_app_dir", lambda: app_dir)
    monkeypatch.setattr(runtime, "get_temp_dir", lambda: temp_dir)
    return app_dir, temp_dir, source_dir


def test_remote_publication_preserves_default_daemon_discovery(isolated_runtime, monkeypatch):
    app_dir, temp_dir, source_dir = isolated_runtime
    runtime.write_ipc_port(49150)
    default_file = paths.get_ipc_port_file()
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8001")
    runtime.write_ipc_port(49151)
    remote_file = paths.get_ipc_port_file()

    assert remote_file != default_file
    assert default_file.read_text() == "49150"
    assert (temp_dir / "artemis-ipc-port").read_text() == "49150"
    assert (source_dir / ".artemis_ipc_port").read_text() == "49150"
    assert remote_file.parent == app_dir
    monkeypatch.delenv("ARTEMIS_IPC_PORT")
    assert runtime.read_ipc_port() == 49151

    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8000")
    assert runtime.read_ipc_port() == 49150


def test_default_discovery_preserves_legacy_file_priority(isolated_runtime):
    _, temp_dir, _ = isolated_runtime
    paths.get_ipc_port_file().write_text("49150")
    (temp_dir / "artemis-ipc-port").write_text("49151")

    assert runtime.read_ipc_port() == 49151


@pytest.mark.parametrize("value", [None, "", "   "])
def test_daemon_port_empty_values_use_legacy_default(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("ARTEMIS_DAEMON_PORT", raising=False)
    else:
        monkeypatch.setenv("ARTEMIS_DAEMON_PORT", value)
    assert get_daemon_port() == 8000


@pytest.mark.parametrize("value", ["invalid", "0", "-1", "65536"])
def test_daemon_port_invalid_values_fail_at_use_not_import(monkeypatch, value):
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", value)
    assert paths.PAUSE_FILE.name.startswith(".artemis_paused")
    with pytest.raises(ValueError, match="1 to 65535"):
        paths.get_pause_file()


def test_invalid_daemon_port_does_not_break_package_import(isolated_runtime):
    app_dir, temp_dir, _ = isolated_runtime
    env = os.environ.copy()
    env.update(
        {
            "ARTEMIS_APP_DIR": str(app_dir),
            "ARTEMIS_DAEMON_PORT": "not-a-port",
            "HOME": str(app_dir),
            "TMPDIR": str(temp_dir),
        }
    )
    result = subprocess.run(
        [sys.executable, "-c", "import artemis; import artemis.config"],
        env=env,
        cwd=os.getcwd(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_fresh_server_state_uses_inherited_daemon_port(isolated_runtime):
    app_dir, temp_dir, _ = isolated_runtime
    env = os.environ.copy()
    env.update(
        {
            "ARTEMIS_APP_DIR": str(app_dir),
            "ARTEMIS_DAEMON_PORT": "8001",
            "HOME": str(app_dir),
            "TMPDIR": str(temp_dir),
        }
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from apps.admin_console.core.state import state; print(state.port)",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "8001"


@pytest.mark.parametrize("value", ["1", "65535"])
def test_daemon_port_accepts_tcp_boundaries(monkeypatch, value):
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", value)
    assert get_daemon_port() == int(value)


@pytest.mark.parametrize("daemon_port", [8000, 8001])
def test_late_shutdown_preserves_restarted_daemons_port(isolated_runtime, monkeypatch, daemon_port):
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", str(daemon_port))
    runtime.write_ipc_port(49152)
    runtime.write_ipc_port(49153)
    monkeypatch.setenv("ARTEMIS_IPC_PORT", "49152")

    runtime.clear_ipc_port()

    assert paths.get_ipc_port_file().read_text() == "49153"
    assert runtime.read_ipc_port() == 49153


def test_remote_shutdown_leaves_local_port_and_pause(isolated_runtime, monkeypatch):
    runtime.write_ipc_port(49154)
    local_file = paths.get_ipc_port_file()
    local_pause = paths.get_pause_file()
    local_pause.write_text("local pause")
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8001")
    runtime.write_ipc_port(49155)
    remote_file = paths.get_ipc_port_file()

    runtime.clear_ipc_port()

    assert not remote_file.exists()
    assert local_file.read_text() == "49154"
    assert local_pause.read_text() == "local pause"


@pytest.mark.parametrize("owner,other", [(8000, 8001), (8001, 8000), (8001, 8002)])
def test_engine_never_reconnects_to_other_daemon(isolated_runtime, monkeypatch, owner, other):
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", str(owner))
    runtime.write_ipc_port(49156)
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", str(other))
    runtime.write_ipc_port(49157)
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", str(owner))
    monkeypatch.setenv("ARTEMIS_IPC_PORT", "49158")

    engine = DataEngine.__new__(DataEngine)
    engine.ipc_socket = None
    engine._ipc_shutdown = False
    engine._ipc_retry_after = 0
    engine._ipc_failure_count = 0
    other_socket = MagicMock()

    def connect(address, **_kwargs):
        if address[1] == 49157:
            return other_socket
        raise OSError("own daemon is unavailable")

    with patch(
        "artemis.data_engine.engine.socket.create_connection", side_effect=connect
    ) as connection:
        assert not engine._connect_ipc_locked(force=True)

    attempted_ports = [call.args[0][1] for call in connection.call_args_list]
    # This daemon's scoped publication supersedes the stale inherited value.
    assert attempted_ports == [49156]
    other_socket.sendall.assert_not_called()


def test_remote_discovery_ignores_legacy_files_and_queries_own_http_port(
    isolated_runtime, monkeypatch
):
    app_dir, temp_dir, source_dir = isolated_runtime
    for path in (
        app_dir / ".artemis_ipc_port",
        temp_dir / "artemis-ipc-port",
        source_dir / ".artemis_ipc_port",
    ):
        path.write_text("49159")
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8001")
    response = MagicMock()
    response.__enter__.return_value = response
    response.status = 200
    response.read.return_value = json.dumps({"ipc_port": 49160}).encode()

    with patch("urllib.request.urlopen", return_value=response) as urlopen:
        assert runtime.read_ipc_port() == 49160

    assert urlopen.call_args.args[0].full_url == "http://127.0.0.1:8001/api/status"


def test_http_discovery_uses_configured_daemon_host(isolated_runtime, monkeypatch):
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8001")
    monkeypatch.setenv("ARTEMIS_DAEMON_HOST", "daemon.internal")
    response = MagicMock()
    response.__enter__.return_value = response
    response.status = 200
    response.read.return_value = json.dumps({"ipc_port": 49161}).encode()

    with patch("urllib.request.urlopen", return_value=response) as urlopen:
        assert runtime.read_ipc_port() == 49161

    assert urlopen.call_args.args[0].full_url == "http://daemon.internal:8001/api/status"


def test_scoped_ipc_file_beats_live_stale_inherited_listener(isolated_runtime, monkeypatch):
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8001")
    stale_listener = socket.socket()
    stale_listener.bind(("127.0.0.1", 0))
    stale_listener.listen()
    stale_listener.settimeout(0.1)
    stale_port = stale_listener.getsockname()[1]
    monkeypatch.setenv("ARTEMIS_IPC_PORT", str(stale_port))

    own_probe = socket.socket()
    own_probe.bind(("127.0.0.1", 0))
    own_port = own_probe.getsockname()[1]
    own_probe.close()
    runtime.atomic_write_runtime_file(paths.get_ipc_port_file(), str(own_port))

    engine = DataEngine.__new__(DataEngine)
    engine.ipc_socket = None
    engine._ipc_socket_lock = threading.Lock()
    engine._ipc_shutdown = False
    engine._ipc_retry_after = 0.0
    engine._ipc_failure_count = 0
    try:
        with engine._ipc_socket_lock:
            assert not engine._connect_ipc_locked(force=True)
        with pytest.raises(TimeoutError):
            stale_listener.accept()
    finally:
        stale_listener.close()


def test_runtime_write_and_owned_clear_are_serialized(tmp_path, monkeypatch):
    target = tmp_path / "state"
    writer_entered = threading.Event()
    allow_writer = threading.Event()
    clear_started = threading.Event()
    original_write = runtime._atomic_write_text_unlocked

    def blocked_write(path, content):
        writer_entered.set()
        assert allow_writer.wait(timeout=2)
        original_write(path, content)

    monkeypatch.setattr(runtime, "_atomic_write_text_unlocked", blocked_write)
    writer = threading.Thread(target=runtime.atomic_write_runtime_file, args=(target, "owner"))
    writer.start()
    assert writer_entered.wait(timeout=2)

    def clear():
        clear_started.set()
        runtime.clear_runtime_file(target, expected="owner")

    clearer = threading.Thread(target=clear)
    clearer.start()
    assert clear_started.wait(timeout=2)
    assert clearer.is_alive()
    allow_writer.set()
    writer.join(timeout=2)
    clearer.join(timeout=2)
    assert not writer.is_alive()
    assert not clearer.is_alive()
    assert not target.exists()


def test_runtime_locks_live_in_app_service_directory(isolated_runtime):
    app_dir, _, source_dir = isolated_runtime
    target = source_dir / ".artemis_server.json"

    runtime.atomic_write_runtime_file(target, "metadata")

    lock_files = list((app_dir / "locks").glob("*.lock"))
    assert len(lock_files) == 1
    assert not lock_files[0].name.startswith(".")
    assert not list(source_dir.glob("*.lock"))


def test_runtime_atomic_replace_retries_transient_sharing_violation(tmp_path, monkeypatch):
    from artemis.runtime import file_utils

    target = tmp_path / "state"
    real_replace = file_utils.os.replace
    attempts = 0

    def flaky_replace(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("reader still holds destination")
        real_replace(source, destination)

    monkeypatch.setattr(file_utils.os, "replace", flaky_replace)

    runtime.atomic_write_runtime_file(target, "published")

    assert attempts == 2
    assert target.read_text(encoding="utf-8") == "published"


def test_llm_pause_path_is_selected_after_import(isolated_runtime, monkeypatch):
    from artemis.services import llm

    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8001")
    monkeypatch.setattr(llm, "_get_current_data_engine", lambda: None)
    pause_file = llm._handle_llm_pause_and_resume(RuntimeError("503 overloaded"))

    assert pause_file == paths.get_pause_file(8001)
    assert pause_file.read_text(encoding="utf-8") == "LLM Error: 503 overloaded"


def test_data_engine_session_pause_cleanup_uses_late_port(isolated_runtime, monkeypatch):
    import artemis.data_engine.engine as engine_module

    monkeypatch.setattr(engine_module.logger, "info", MagicMock())
    monkeypatch.setattr(engine_module.logger, "debug", MagicMock())
    monkeypatch.setattr(engine_module.logger, "error", MagicMock())
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8001")
    pause_file = paths.get_pause_file()
    pause_file.write_text("paused", encoding="utf-8")
    engine = DataEngine.__new__(DataEngine)
    engine.storage = MagicMock()
    engine.storage.get_steps.return_value = []
    engine.current_session_id = None
    engine._step_number_cache = {}
    engine.current_step_number = 0
    engine._publish = MagicMock()

    session_id = engine.start_session("late scoped session")
    assert not pause_file.exists()
    pause_file.write_text("paused again", encoding="utf-8")
    session = MagicMock(end_time=None, status="running")
    session.model_dump.return_value = {"session_id": str(session_id)}
    engine.storage.get_session.return_value = session
    with patch("artemis.services.token_meter.log_session_summary"):
        engine.end_session()
    assert not pause_file.exists()
    engine_module._CURRENT_DATA_ENGINE = None


def test_pause_and_resume_follow_port_selected_after_import(isolated_runtime, monkeypatch):
    from apps.admin_console.core.state import state
    from apps.admin_console.services.task_queue_service import TaskQueueService

    local_pause = paths.get_pause_file()
    local_pause.write_text("LLM Error: local failure")
    assert state.is_paused
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8001")
    assert not state.is_paused
    assert not TaskQueueService.resume_task()
    assert local_pause.exists()
    remote_pause = paths.get_pause_file()
    remote_pause.write_text("LLM Error: remote failure")
    assert state.paused_error == "remote failure"

    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8000")
    TaskQueueService._clear_pause_file()
    assert not local_pause.exists()
    assert remote_pause.exists()
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8001")
    assert TaskQueueService.resume_task()
    assert not remote_pause.exists()


def test_foreground_server_sets_worker_and_pause_scope(isolated_runtime, monkeypatch):
    from apps.admin_console import server

    monkeypatch.setattr(server.state, "host", "127.0.0.1")
    monkeypatch.setattr(server.state, "port", 8000)
    observed = []

    def run():
        observed.append(paths.get_pause_file().name)
        assert not server.state.is_paused

    with (
        patch.object(server, "write_server_info"),
        patch.object(server, "clear_server_info"),
        patch.object(server, "ArtemisUvicornServer") as uvicorn_server,
    ):
        uvicorn_server.return_value.run.side_effect = run
        server.run_ui_server("127.0.0.1", 8001)

    assert observed == [".artemis_paused-8001"]
