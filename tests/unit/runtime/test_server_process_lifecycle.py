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

"""Unit tests for Artemis Server Lifecycle Management and API Endpoints."""

import asyncio
import json
import os
from unittest.mock import MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from apps.admin_console import server as server_module
from apps.admin_console.server import LIFECYCLE_TOKEN, app
from artemis.runtime.server_lifecycle import (
    clear_server_info,
    find_server_pids,
    get_server_status,
    is_port_in_use,
    read_server_info,
    request_graceful_shutdown,
    stop_server,
    write_server_info,
)


def test_write_read_clear_server_info(tmp_path, monkeypatch):
    """Verify write, read, and clear round-trip for server metadata file."""
    fake_info_file = tmp_path / "test_server.json"
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.get_server_info_file", lambda _port=None: fake_info_file
    )

    # Initial read should be None
    assert read_server_info() is None

    # Write info
    written = write_server_info(port=8888, host="127.0.0.1", pid=99999)
    assert written == fake_info_file
    assert fake_info_file.exists()

    # Read back
    info = read_server_info()
    assert info is not None
    assert info["pid"] == 99999
    assert info["port"] == 8888
    assert info["host"] == "127.0.0.1"
    assert "started_at" in info

    # A stop targeting another port must not erase this server's metadata.
    clear_server_info(port=9999)
    assert fake_info_file.exists()

    # Clear matching info
    clear_server_info(port=8888)
    assert not fake_info_file.exists()
    assert read_server_info() is None


def test_server_metadata_is_scoped_by_daemon_port(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTEMIS_APP_DIR", str(tmp_path))
    legacy = write_server_info(port=8000, pid=80000, lifecycle_token="legacy")
    scoped = write_server_info(port=8001, pid=80010, lifecycle_token="scoped")

    assert legacy.name == ".artemis_server.json"
    assert scoped.name == ".artemis_server-8001.json"
    assert read_server_info(8000)["pid"] == 80000
    assert read_server_info(8001)["pid"] == 80010

    clear_server_info(port=8001, lifecycle_token="wrong")
    assert scoped.exists()
    clear_server_info(port=8001, lifecycle_token="scoped")
    assert not scoped.exists()
    assert legacy.exists()
    clear_server_info(port=8000, lifecycle_token="legacy")


def test_find_server_pids_from_metadata(tmp_path, monkeypatch):
    """Verify find_server_pids discovers PID saved in metadata file."""
    fake_info_file = tmp_path / "test_server.json"
    fake_info_file.write_text(
        json.dumps({"pid": os.getpid(), "port": 8000, "started_at": 100.0}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.get_server_info_file", lambda _port=None: fake_info_file
    )
    monkeypatch.setattr("artemis.runtime.server_lifecycle.is_port_in_use", lambda port, **k: True)

    pids = find_server_pids(8000)
    assert os.getpid() in pids


def test_get_server_status_offline(monkeypatch):
    """Verify get_server_status returns correct structure when server is offline."""
    monkeypatch.setattr("artemis.runtime.server_lifecycle.is_port_in_use", lambda port, **k: False)
    monkeypatch.setattr("artemis.runtime.server_lifecycle.find_server_pids", lambda port: [])
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.read_server_info", lambda _port=None: None
    )

    status = get_server_status(8000)
    assert status["running"] is False
    assert status["port"] == 8000
    assert status["pids"] == []
    assert status["url"] is None


def test_get_server_status_online(monkeypatch):
    """Verify get_server_status returns correct structure when server is online."""
    monkeypatch.setattr("artemis.runtime.server_lifecycle.is_port_in_use", lambda port, **k: True)
    monkeypatch.setattr("artemis.runtime.server_lifecycle.find_server_pids", lambda port: [12345])
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.read_server_info",
        lambda _port=None: {"pid": 12345, "port": 8000, "started_at": 1000.0},
    )

    status = get_server_status(8000)
    assert status["running"] is True
    assert status["port"] == 8000
    assert status["pids"] == [12345]
    assert status["active_pid"] == 12345
    assert status["url"] == "http://localhost:8000"
    assert status["admin_url"] == "http://localhost:8000/admin"
    assert status["uptime_seconds"] is not None


def test_stop_server_when_not_running(monkeypatch):
    """Verify stop_server returns early when no server is running."""
    monkeypatch.setattr("artemis.runtime.server_lifecycle.is_port_in_use", lambda port, **k: False)
    monkeypatch.setattr("artemis.runtime.server_lifecycle.find_server_pids", lambda port: [])

    success, msg, stopped = stop_server(8000)
    assert success is True
    assert stopped == []
    assert "No active server" in msg


def test_server_main_parses_non_default_bind_address(monkeypatch):
    run_server = MagicMock()
    monkeypatch.setattr(server_module, "run_ui_server", run_server)

    server_module.main(["--host", "127.0.0.1", "--port", "9123"])

    run_server.assert_called_once_with(host="127.0.0.1", port=9123)


def test_server_main_explicit_port_ignores_invalid_daemon_env(monkeypatch):
    run_server = MagicMock()
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "junk")
    monkeypatch.setattr(server_module, "run_ui_server", run_server)

    server_module.main(["--port", "8765"])

    run_server.assert_called_once_with(host="127.0.0.1", port=8765)


@pytest.mark.parametrize(
    ("sidecar_port", "expected_port"),
    [("", 8001), ("   ", 8001), ("9000", 9000)],
)
def test_server_main_ignores_blank_sidecar_port(monkeypatch, sidecar_port, expected_port):
    run_server = MagicMock()
    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8001")
    monkeypatch.setenv("ANTIGRAVITY_SIDECAR_WEB_PORT", sidecar_port)
    monkeypatch.setattr(server_module, "run_ui_server", run_server)

    server_module.main([])

    run_server.assert_called_once_with(host="127.0.0.1", port=expected_port)


@pytest.mark.parametrize(
    ("cmdline", "environment", "selected"),
    [
        (["python", "-m", "apps.admin_console.server"], {}, 8000),
        (["artemis", "ui"], {"ARTEMIS_DAEMON_PORT": "8001"}, 8001),
        (["artemis", "ui", "-p8001"], {}, 8001),
        (["artemis", "ui", "--port", "08001"], {}, 8001),
        (["artemis", "ui", "--port=8001"], {}, 8001),
    ],
)
def test_process_table_port_resolution(cmdline, environment, selected):
    from artemis.runtime.server_lifecycle import _cmdline_selects_port_with_env

    assert _cmdline_selects_port_with_env(cmdline, selected, environment)
    assert not _cmdline_selects_port_with_env(cmdline, 9000, environment)


def test_process_table_fallback_requires_exact_daemon_argv(monkeypatch):
    import psutil

    class Process:
        def __init__(self, pid, cmdline, environment=None, denied=False):
            self.info = {"pid": pid, "cmdline": cmdline}
            self.environment = environment or {}
            self.denied = denied

        def environ(self):
            if self.denied:
                raise psutil.AccessDenied(self.info["pid"])
            return self.environment

    python = os.sys.executable
    processes = [
        Process(4242, [python, "/venv/bin/artemis", "ui"]),
        Process(4343, [python, "-m", "apps.admin_console.server"]),
        Process(4444, [python, "/venv/bin/artemis-admin"]),
        Process(
            5001,
            [python, "/venv/bin/artemis", "ui"],
            {"ARTEMIS_DAEMON_PORT": "8001"},
        ),
        Process(5002, [python, "/venv/bin/artemis", "ui", "-p8001"]),
        Process(5003, [python, "/venv/bin/artemis", "ui"], denied=True),
        Process(5004, [python, "/venv/bin/artemis", "ui", "--port=8001"], denied=True),
        Process(6001, [python, "/venv/bin/artemis", "run", "tap the ui button"]),
        Process(6002, [python, "/Users/luis/.venv/bin/artemis", "mcp"]),
        Process(6003, ["/usr/bin/uv", "run", "artemis", "ui", "--open"]),
        Process(6004, [python, "/venv/bin/artemis", "restart", "--foreground"]),
        Process(6005, [python, "/venv/bin/artemis", "restart"]),
        Process(6006, [python, "-m", "apps.admin_console.server_helper"]),
    ]

    monkeypatch.setattr("artemis.runtime.server_lifecycle.shutil.which", lambda _name: None)
    monkeypatch.setattr("artemis.runtime.server_lifecycle.is_port_in_use", lambda _port: True)
    monkeypatch.setattr(psutil, "net_connections", MagicMock(side_effect=psutil.AccessDenied()))
    monkeypatch.setattr(psutil, "process_iter", lambda _attrs: processes)
    monkeypatch.setattr("artemis.runtime.server_lifecycle.read_server_info", lambda _port: None)

    assert find_server_pids(8000) == [4242, 4343, 4444, 6003, 6004]
    assert find_server_pids(8001) == [5001, 5002, 5004]


def test_request_graceful_shutdown_uses_metadata_token(monkeypatch):
    response = MagicMock(status=202)
    response.__enter__.return_value = response
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.read_server_info",
        lambda _port=None: {"port": 9123, "lifecycle_token": "local-secret"},
    )
    urlopen = MagicMock(return_value=response)
    monkeypatch.setattr("artemis.runtime.server_lifecycle.urllib.request.urlopen", urlopen)

    assert request_graceful_shutdown(9123) is True
    request = urlopen.call_args.args[0]
    assert request.full_url == "http://127.0.0.1:9123/api/system/shutdown"
    assert request.get_header("X-artemis-lifecycle-token") == "local-secret"


def test_stop_server_prefers_graceful_shutdown(monkeypatch):
    monkeypatch.setattr("artemis.runtime.server_lifecycle._is_artemis_pid", lambda pid, port: True)
    monkeypatch.setattr("artemis.runtime.server_lifecycle.find_server_pids", lambda port: [12345])
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.request_graceful_shutdown", lambda port, timeout: True
    )
    monkeypatch.setattr("artemis.runtime.server_lifecycle.is_port_in_use", lambda port: False)
    monkeypatch.setattr("artemis.runtime.server_lifecycle._any_pid_alive", lambda pids: False)
    terminate = MagicMock()
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.ProcessSupervisor.terminate_tree", terminate
    )
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.DeviceExecutionLock.cleanup_stale_locks", lambda: 0
    )
    monkeypatch.setattr("artemis.runtime.server_lifecycle.clear_server_info", lambda **kwargs: None)

    success, msg, stopped = stop_server(9123)

    assert success is True
    assert stopped == [12345]
    assert "gracefully" in msg
    terminate.assert_not_called()


def test_stop_server_terminates_tree(monkeypatch):
    """Verify stop_server calls ProcessSupervisor.terminate_tree and returns stopped pids."""
    terminated_pids = []

    monkeypatch.setattr("artemis.runtime.server_lifecycle._is_artemis_pid", lambda pid, port: True)
    monkeypatch.setattr("artemis.runtime.server_lifecycle.find_server_pids", lambda port: [12345])
    port_in_use = [True, False]

    def mock_in_use(port, **kwargs):
        if port_in_use:
            return port_in_use.pop(0)
        return False

    monkeypatch.setattr("artemis.runtime.server_lifecycle.is_port_in_use", mock_in_use)
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.request_graceful_shutdown", lambda port, timeout: False
    )
    monkeypatch.setattr(
        "artemis.runtime.supervisor.ProcessSupervisor.terminate_tree",
        lambda pid, timeout_seconds=4.0: terminated_pids.append(pid) or True,
    )
    monkeypatch.setattr(
        "artemis.runtime.device_lock.DeviceExecutionLock.cleanup_stale_locks",
        lambda: 1,
    )
    reconcile = MagicMock(return_value=1)
    monkeypatch.setattr("artemis.runtime.server_lifecycle._reconcile_orphaned_sessions", reconcile)

    success, msg, stopped = stop_server(8000)
    assert success is True
    assert stopped == [12345]
    assert 12345 in terminated_pids
    assert "stopped" in msg.lower()
    assert "Reconciled 1 interrupted session" in msg
    reconcile.assert_called_once_with()


@pytest.mark.asyncio
async def test_api_server_status():
    """Verify GET /api/system/server-status returns server runtime metadata."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
        response = await client.get("/api/system/server-status")
        assert response.status_code == 200
        data = response.json()
        assert "port" in data
        assert "running" in data
        assert "current_pid" in data


@pytest.mark.asyncio
async def test_api_restart_endpoint(monkeypatch):
    """Verify POST /api/system/restart accepts request and schedules restart."""
    from apps.admin_console.core.state import state

    monkeypatch.setenv("ARTEMIS_DAEMON_PORT", "8001")
    monkeypatch.setattr(state, "port", 8000)
    with patch("threading.Thread") as mock_thread:
        mock_instance = MagicMock()
        mock_thread.return_value = mock_instance

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://localhost"
        ) as client:
            response = await client.post("/api/system/restart")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "restarting"
            assert data["port"] == 8001
            assert (
                "reconnection" in data["message"].lower() or "restarting" in data["message"].lower()
            )
            mock_thread.assert_called_once()
            mock_instance.start.assert_called_once()


@pytest.mark.asyncio
async def test_api_shutdown_endpoint():
    """Verify shutdown is authenticated and drives Uvicorn's graceful exit flag."""
    fake_server = MagicMock(should_exit=False)
    app.state.uvicorn_server = fake_server

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
        denied = await client.post("/api/system/shutdown")
        assert denied.status_code == 403

        response = await client.post(
            "/api/system/shutdown",
            headers={"X-Artemis-Lifecycle-Token": LIFECYCLE_TOKEN},
        )
        assert response.status_code == 202
        assert response.json()["status"] == "shutting_down"
        await asyncio.sleep(0.1)

    assert fake_server.should_exit is True
    app.state.uvicorn_server = None


@pytest.mark.asyncio
async def test_api_shutdown_signals_reload_parent_after_response(monkeypatch):
    import signal

    app.state.uvicorn_server = None
    monkeypatch.setenv("ARTEMIS_UVICORN_RELOAD_PARENT_PID", "4321")
    kill = MagicMock()
    monkeypatch.setattr("apps.admin_console.routers.system.os.kill", kill)
    monkeypatch.setattr("apps.admin_console.routers.system.os.getppid", lambda: 4321)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
        response = await client.post(
            "/api/system/shutdown",
            headers={"X-Artemis-Lifecycle-Token": LIFECYCLE_TOKEN},
        )
        assert response.status_code == 202
        await asyncio.sleep(0.1)

    kill.assert_called_once_with(4321, signal.SIGINT)


@pytest.mark.asyncio
async def test_api_shutdown_does_not_signal_stale_reload_parent(monkeypatch):
    import signal

    app.state.uvicorn_server = None
    monkeypatch.setenv("ARTEMIS_UVICORN_RELOAD_PARENT_PID", "4321")
    monkeypatch.setattr("apps.admin_console.routers.system.os.getppid", lambda: 9999)
    monkeypatch.setattr("apps.admin_console.routers.system.os.getpid", lambda: 8765)
    kill = MagicMock()
    monkeypatch.setattr("apps.admin_console.routers.system.os.kill", kill)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost") as client:
        response = await client.post(
            "/api/system/shutdown",
            headers={"X-Artemis-Lifecycle-Token": LIFECYCLE_TOKEN},
        )
        assert response.status_code == 202
        await asyncio.sleep(0.1)

    kill.assert_called_once_with(8765, signal.SIGINT)


def _stop_setup(monkeypatch, pids, still_in_use):
    terminated = []
    monkeypatch.setattr("artemis.runtime.server_lifecycle.find_server_pids", lambda port: pids)
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.is_port_in_use", lambda port, **kw: still_in_use
    )
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.request_graceful_shutdown", lambda port, timeout: False
    )
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.ProcessSupervisor.terminate_tree",
        lambda pid, timeout_seconds=4.0: terminated.append(pid) or True,
    )
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.DeviceExecutionLock.cleanup_stale_locks", lambda: 0
    )
    monkeypatch.setattr("artemis.runtime.server_lifecycle._reconcile_orphaned_sessions", lambda: 0)
    monkeypatch.setattr("artemis.runtime.server_lifecycle.time.sleep", lambda s: None)
    return terminated


def test_stop_server_does_not_kill_a_foreign_listener(monkeypatch):
    terminated = _stop_setup(monkeypatch, [4242], still_in_use=True)
    monkeypatch.setattr("artemis.runtime.server_lifecycle.read_server_info", lambda port: None)
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle._pid_cmdline", lambda pid: ["/usr/bin/some-other-app"]
    )

    success, msg, stopped = stop_server(8001, timeout=0.2)

    assert terminated == []
    assert stopped == []
    assert success is False
    assert "not an Artemis server" in msg


def test_stop_server_kills_the_pid_recorded_in_its_metadata(monkeypatch):
    terminated = _stop_setup(monkeypatch, [4242], still_in_use=False)
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.read_server_info",
        lambda port: {"pid": 4242, "port": port, "started_at": 1000.0},
    )
    monkeypatch.setattr("artemis.runtime.server_lifecycle._pid_cmdline", lambda pid: [])
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle._process_predates_record", lambda pid, at: True
    )

    success, _, stopped = stop_server(8001, timeout=0.2)

    assert success is True
    assert terminated == [4242] == stopped


def test_cli_stop_fails_when_the_port_stays_busy(monkeypatch):
    import typer

    from artemis.interfaces.cli.commands import server_lifecycle as sl_cmd

    monkeypatch.setattr(sl_cmd, "find_server_pids", lambda port: [7])
    monkeypatch.setattr(sl_cmd, "load_session_reconciler", lambda: None)
    monkeypatch.setattr(
        sl_cmd, "stop_server", lambda **kw: (False, "Port 8001 remains occupied", [7])
    )

    with pytest.raises(typer.Exit) as failed:
        sl_cmd.stop_command(port=8001, force=False)

    assert failed.value.exit_code == 1


@pytest.mark.parametrize("running", [True, False])
def test_cli_status_hints_keep_the_selected_port(monkeypatch, running):
    import io

    from rich.console import Console

    from artemis.interfaces.cli.commands import server_lifecycle as sl_cmd

    out = io.StringIO()
    monkeypatch.setattr(sl_cmd, "console", Console(file=out, width=200))
    monkeypatch.setattr(
        sl_cmd,
        "get_server_status",
        lambda port: {
            "running": running,
            "port": port,
            "pids": [7],
            "active_pid": 7,
            "uptime_seconds": 1.0,
            "url": f"http://localhost:{port}",
            "admin_url": f"http://localhost:{port}/admin",
            "metadata": {},
        },
    )

    sl_cmd.status_command(port=8001)

    text = " ".join(out.getvalue().split()) + " "
    commands = ["artemis restart", "artemis stop"] if running else ["artemis ui", "./start.sh"]
    for command in commands:
        assert f"{command} --port 8001 " in text or f"{command} --port 8001[" in text


def test_stop_server_ignores_a_recycled_pid_from_stale_metadata(monkeypatch):
    """A crashed daemon's file names a PID the OS gave to another program."""
    import psutil

    terminated = _stop_setup(monkeypatch, [4242], still_in_use=False)
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.read_server_info",
        lambda port: {"pid": 4242, "port": port, "started_at": 1000.0},
    )
    monkeypatch.setattr("artemis.runtime.server_lifecycle._pid_cmdline", lambda pid: ["vim"])
    monkeypatch.setattr(psutil, "Process", lambda pid: MagicMock(create_time=lambda: 5000.0))

    stop_server(8001, timeout=0.2)

    assert terminated == []


def test_process_predates_record_boundaries(monkeypatch):
    import psutil

    from artemis.runtime.server_lifecycle import _process_predates_record

    monkeypatch.setattr(psutil, "Process", lambda pid: MagicMock(create_time=lambda: 1000.0))
    assert _process_predates_record(1, 1000.0) is True
    assert _process_predates_record(1, 996.0) is True  # within the slack
    assert _process_predates_record(1, 990.0) is False  # born after the record
    assert _process_predates_record(1, None) is False
    assert _process_predates_record(1, True) is False

    def gone(pid):
        raise psutil.NoSuchProcess(pid)

    monkeypatch.setattr(psutil, "Process", gone)
    assert _process_predates_record(1, 1000.0) is False


def test_stop_server_second_discovery_cannot_pull_in_a_foreign_process(monkeypatch):
    """A foreign service took the port after the first discovery: it must survive."""
    terminated = _stop_setup(monkeypatch, [], still_in_use=True)
    calls = iter([[4242], [9999]])
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.find_server_pids", lambda port: next(calls, [9999])
    )
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle._is_artemis_pid", lambda pid, port: pid == 4242
    )

    success, _, _ = stop_server(8001, timeout=0.2)

    assert 9999 not in terminated
    assert success is False


def test_stop_server_does_not_report_a_process_that_would_not_die(monkeypatch):
    _stop_setup(monkeypatch, [4242], still_in_use=True)
    monkeypatch.setattr("artemis.runtime.server_lifecycle._is_artemis_pid", lambda pid, port: True)
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.ProcessSupervisor.terminate_tree",
        lambda pid, timeout_seconds=4.0: False,
    )

    success, _, stopped = stop_server(8001, timeout=0.2)

    assert stopped == []
    assert success is False


def test_windows_netstat_matches_the_port_exactly(monkeypatch):
    from artemis.runtime import server_lifecycle as sl

    out = (
        "  TCP    0.0.0.0:18810    0.0.0.0:0    LISTENING    111\n"
        "  TCP    0.0.0.0:1881     0.0.0.0:0    LISTENING    222\n"
    )
    monkeypatch.setattr(sl.sys, "platform", "win32")
    monkeypatch.setattr(sl, "read_server_info", lambda port: None)
    monkeypatch.setattr(sl.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        sl.subprocess,
        "run",
        lambda *a, **k: MagicMock(returncode=0, stdout=out),
    )
    monkeypatch.setattr(sl, "is_port_in_use", lambda port, **kw: False)

    assert sl.find_server_pids(1881) == [222]


def test_cli_restart_stops_when_the_old_server_cannot_be_stopped(monkeypatch):
    import typer

    from artemis.interfaces.cli.commands import server_lifecycle as sl_cmd

    spawned = []
    monkeypatch.setattr(sl_cmd, "find_server_pids", lambda port: [])
    monkeypatch.setattr(sl_cmd, "load_session_reconciler", lambda: None)
    monkeypatch.setattr(sl_cmd, "stop_server", lambda **kw: (False, "Port busy", []))
    monkeypatch.setattr(sl_cmd, "spawn_daemon", lambda **kw: spawned.append(kw))
    monkeypatch.setattr(sl_cmd, "ensure_showcase_built", lambda console: None)

    with pytest.raises(typer.Exit) as failed:
        sl_cmd.restart_command(host="127.0.0.1", port=8001, daemon=True, force=False)

    assert failed.value.exit_code == 1
    assert spawned == []


def test_stop_server_with_a_recycled_pid_and_a_free_port_reports_nothing_running(monkeypatch):
    """Stale metadata, PID now owned by an unrelated program, nobody listens: not a failure."""
    import psutil

    terminated = _stop_setup(monkeypatch, [4242], still_in_use=False)
    cleared = []
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.read_server_info",
        lambda port: {"pid": 4242, "port": port, "started_at": 1000.0},
    )
    monkeypatch.setattr("artemis.runtime.server_lifecycle._pid_cmdline", lambda pid: ["vim"])
    monkeypatch.setattr(psutil, "Process", lambda pid: MagicMock(create_time=lambda: 5000.0))
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.clear_server_info", lambda port=None: cleared.append(port)
    )

    success, _, stopped = stop_server(8001, timeout=0.2)

    assert success is True and stopped == [] and terminated == []
    assert cleared == [8001]


@pytest.mark.parametrize(
    ("cmdline", "trusted"),
    [
        (["/venv/bin/python", "-m", "apps.admin_console.server", "--port", "8001"], True),
        (["/venv/bin/python", "-m", "apps.admin_console.server", "--port", "9999"], False),
        (["vim", "notes.txt"], False),
        ([], False),
    ],
)
def test_clock_jump_does_not_disown_the_real_daemon(monkeypatch, cmdline, trusted):
    import psutil

    from artemis.runtime.server_lifecycle import _is_artemis_pid

    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.read_server_info",
        lambda port: {"pid": 4242, "port": port, "started_at": 1000.0},
    )
    # The process looks 30 s younger than its record after a clock step.
    monkeypatch.setattr(psutil, "Process", lambda pid: MagicMock(create_time=lambda: 1030.0))
    monkeypatch.setattr("artemis.runtime.server_lifecycle._pid_cmdline", lambda pid: cmdline)

    assert _is_artemis_pid(4242, 8001) is trusted


def test_stop_server_reports_a_pid_that_the_second_attempt_stopped(monkeypatch):
    attempts = []

    def flaky(pid, timeout_seconds=4.0):
        attempts.append(pid)
        return len(attempts) > 1  # the first attempt fails, the retry works

    _stop_setup(monkeypatch, [4242], still_in_use=True)
    ports = iter([True, True, False, False, False, False])
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.is_port_in_use", lambda port, **kw: next(ports, False)
    )
    monkeypatch.setattr("artemis.runtime.server_lifecycle._is_artemis_pid", lambda pid, port: True)
    monkeypatch.setattr("artemis.runtime.server_lifecycle.ProcessSupervisor.terminate_tree", flaky)
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle.time.time", iter(range(0, 1000, 1)).__next__
    )

    success, _, stopped = stop_server(8001, timeout=0.2)

    assert success is True
    assert stopped == [4242]


@pytest.mark.parametrize(
    ("environ", "trusted"),
    [
        ({"ARTEMIS_DAEMON_PORT": "8001"}, True),
        ({"ARTEMIS_DAEMON_PORT": "9999"}, False),
        (None, False),  # environment unreadable
    ],
)
def test_daemon_port_from_its_environment_is_honoured(monkeypatch, environ, trusted):
    import psutil

    from artemis.runtime.server_lifecycle import _is_artemis_pid

    monkeypatch.setattr("artemis.runtime.server_lifecycle.read_server_info", lambda port: None)
    monkeypatch.setattr(
        "artemis.runtime.server_lifecycle._pid_cmdline",
        lambda pid: ["/venv/bin/python", "-m", "apps.admin_console.server"],
    )

    def environ_reader():
        if environ is None:
            raise psutil.AccessDenied(4242)
        return environ

    monkeypatch.setattr(psutil, "Process", lambda pid: MagicMock(environ=environ_reader))

    assert _is_artemis_pid(4242, 8001) is trusted
