"""Regression tests for independent daemon IPC discovery and pause state."""

import json
from unittest.mock import MagicMock, patch

import pytest

from artemis.config import paths, runtime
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
    monkeypatch.delenv("ARTEMIS_IPC_PORT", raising=False)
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
    assert attempted_ports == [49158, 49156]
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
    assert TaskQueueService.resume_task()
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
