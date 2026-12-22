"""Shared-ADB target binding and lifecycle coverage; no real adb or daemon traffic."""

import asyncio
import socket
import urllib.request
import importlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from artemis.config import settings
from artemis.core.diagnostics import adb_keys
from artemis.core.diagnostics.adb_server_connection import AdbServerConnectionManager
from artemis.core.diagnostics.engine import ReadinessEngine
from artemis.core.diagnostics.probes.adb_probe import AdbDeviceProbe
from artemis.core.diagnostics.schema import DeviceInfo, ProbeCategory, ProbeResult, ProbeStatus
from artemis.runtime import device_pool, trace_store
from artemis.runtime.adb_endpoint import AdbEndpoint, AdbTarget, local_adb_server_control_allowed
from artemis.runtime.device_pool import DevicePool, DeviceStatus
from artemis.runtime.serial_policy import (
    REQUIRE_SERIAL_MESSAGE,
    diagnostic_serial,
    diagnostic_target,
)
from apps.admin_console.routers import tasks
from apps.admin_console.schemas.task_schema import RunRequest
from apps.admin_console.services.task_queue_service import TaskQueueService
from mcp_server.tools import diagnose, task_runner

LOCAL_ENV = {
    "ADB_SERVER_SOCKET": "tcp:127.0.0.1:5037",
    "ANDROID_ADB_SERVER_ADDRESS": "127.0.0.1",
    "ANDROID_ADB_SERVER_HOST": "127.0.0.1",
    "ADB_HOST": "127.0.0.1",
    "ANDROID_ADB_SERVER_PORT": "5037",
    "ADB_PORT": "5037",
}
CLIENT_ENV = {
    **LOCAL_ENV,
    "ADB_SERVER_SOCKET": "tcp:127.0.0.1:15037",
    "ANDROID_ADB_SERVER_PORT": "15037",
    "ADB_PORT": "15037",
}
REMOTE_ENV = [
    {"ADB_SERVER_SOCKET": "tcp:127.0.0.1:15037"},
    CLIENT_ENV,
    {"ANDROID_ADB_SERVER_PORT": "15037"},
    {"ANDROID_ADB_SERVER_ADDRESS": "10.0.0.5"},
    {"ANDROID_ADB_SERVER_HOST": "10.0.0.5"},
    {"ADB_HOST": "10.0.0.5"},
    {"ADB_PORT": "15037"},
    *(
        {"ADB_SERVER_SOCKET": socket}
        for socket in [
            "localfilesystem:/tmp/adb",
            "localabstract:adb",
            "garbage",
            "tcp:localhost",
            "tcp:localhost:bad",
            "tcp:localhost:5037:extra",
            "tcp:10.0.0.5:5037",
            "tcp:[::1]:15037",
            "tcp:15037",
            "tcp:::1:5037",
            "tcp:localhost:" + "9" * 5000,
        ]
    ),
]
LOCAL_SOCKETS = ["tcp:127.0.0.1:5037", "tcp:localhost:5037", "tcp:[::1]:5037", "tcp:5037"]


@pytest.fixture(autouse=True)
def local_environment(monkeypatch, tmp_path):
    def no_network(*args, **kwargs):
        pytest.fail(f"Unexpected real network/discovery call: {args!r}")

    for attribute in ["connect", "connect_ex"]:
        monkeypatch.setattr(socket.socket, attribute, no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(urllib.request, "urlopen", no_network)

    # Resolve all default keys inside this test and fail before any external key I/O.
    monkeypatch.setenv("ADB_VENDOR_KEYS", str(tmp_path / "adbkey"))
    original_key_paths = adb_keys.get_adb_key_paths

    def guarded_key_paths():
        paths = original_key_paths()
        if any(not path.resolve().is_relative_to(tmp_path.resolve()) for path in paths):
            pytest.fail(f"ADB key paths outside tmp_path: {paths!r}")
        return paths

    monkeypatch.setattr(adb_keys, "get_adb_key_paths", guarded_key_paths)

    # Model ARTEMIS's normal generated socket instead of deleting it.
    for key, value in LOCAL_ENV.items():
        monkeypatch.setenv(key, value)
    for key in [
        "ARTEMIS_REQUIRE_SERIAL",
        "ARTEMIS_STANDALONE",
        "ARTEMIS_TASK_WORKER",
        "ARTEMIS_DEVICE_QUEUE_TICKET",
        "ARTEMIS_CLOUD_MODE",
        "ADB_DEVICE_SERIAL",
        "ARTEMIS_DEVICE_ID",
        "ARTEMIS_ADB_ENDPOINT_ID",
    ]:
        monkeypatch.setenv(key, os.environ.get(key, ""))
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(settings, "ADB_HOST", "127.0.0.1")
    monkeypatch.setattr(settings, "ADB_PORT", 5037)
    monkeypatch.setattr(settings, "ADB_DEVICE_SERIAL", None)
    monkeypatch.setattr(trace_store, "TRACES_DIR", str(tmp_path / "traces"))
    monkeypatch.setattr("artemis.runtime.device_lock.get_temp_dir", lambda *_: tmp_path)


def adb_probe(devices=None, status=ProbeStatus.PASS):
    return ProbeResult(
        id="android_adb",
        category=ProbeCategory.DEVICE,
        title="ADB",
        summary="Ready",
        description="Ready",
        status=status,
        metadata={"installed": True, "devices": devices or []},
    )


def assert_restart_commands(run):
    commands = [call.args[0][1] for call in run.call_args_list]
    assert commands.count("kill-server") == 1
    assert commands.count("start-server") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("socket", LOCAL_SOCKETS)
async def test_local_socket_allows_lifecycle_and_advice(monkeypatch, tmp_path, socket):
    monkeypatch.setenv("ADB_SERVER_SOCKET", socket)
    assert local_adb_server_control_allowed()
    private, public = tmp_path / "adbkey", tmp_path / "adbkey.pub"
    private.write_bytes(b"")
    monkeypatch.setattr(adb_keys, "get_adb_key_paths", lambda: (private, public))
    with patch("subprocess.run") as run:
        run.return_value.returncode = 0
        assert adb_keys.heal_adb_keys(adb_path="adb")["repaired"]
        assert_restart_commands(run)
        run.reset_mock()
        assert not (await ReadinessEngine().restart_adb_server()).get("skipped")
        assert_restart_commands(run)
    proc = SimpleNamespace(communicate=AsyncMock(return_value=(b"", b"")))
    with (
        patch.object(device_pool, "_resolve_adb", return_value="adb"),
        patch("asyncio.create_subprocess_exec", return_value=proc) as spawn,
    ):
        await device_pool._start_adb_server(1)
    assert spawn.call_args.args[:2] == ("adb", "start-server")
    from artemis.core.diagnostics.device_smoke import fix_for_error

    assert "kill-server" in str(fix_for_error("offline", "wanted"))
    assert "kill-server" in str(
        ReadinessEngine._crashed_probe_result(AdbDeviceProbe(), TimeoutError()).actions
    )
    monkeypatch.setattr(diagnose, "_collect_logs", lambda _: {})
    monkeypatch.setattr(diagnose, "_task_state", lambda: {})
    monkeypatch.setattr(diagnose, "_emulator_status", lambda: {})
    assert "kill-server" in str(diagnose._timeout_response([]))


@pytest.mark.asyncio
@pytest.mark.parametrize("activation", ["synchronize", "use_local", "worker"])
async def test_generated_local_socket_remains_local(monkeypatch, tmp_path, activation):
    monkeypatch.setattr(
        adb_keys, "get_adb_key_paths", lambda: (tmp_path / "adbkey", tmp_path / "adbkey.pub")
    )
    manager = AdbServerConnectionManager(env_files=[])
    if activation == "synchronize":
        manager.synchronize_environment()
    elif activation == "use_local":
        await manager.use_local_server(persist=False)
    else:
        _, environment = TaskQueueService._build_worker_invocation(
            {"device_serial": "wanted"},
            "run",
            "session",
            "Goal",
            "flash",
            AdbTarget(AdbEndpoint.local(), "wanted"),
        )
        for key in LOCAL_ENV:
            monkeypatch.setenv(key, environment[key])
    assert os.environ["ADB_SERVER_SOCKET"] == "tcp:127.0.0.1:5037"
    assert local_adb_server_control_allowed()
    with patch("subprocess.run") as run:
        run.return_value.returncode = 0
        assert not (await ReadinessEngine().restart_adb_server()).get("skipped")
        assert_restart_commands(run)


def test_clean_process_engine_import_preserves_local_lifecycle(tmp_path):
    # A fresh Python process is necessary to exercise import-time activation.
    environment = {key: value for key, value in os.environ.items() if key not in LOCAL_ENV}
    for key, folder in [
        ("HOME", "home"),
        ("TMPDIR", "tmp"),
        ("UV_CACHE_DIR", "uv-cache"),
        ("ARTEMIS_APP_DIR", "app"),
    ]:
        path = tmp_path / folder
        path.mkdir()
        environment[key] = str(path)
    environment.update(
        {key: value for key, value in LOCAL_ENV.items() if key != "ADB_SERVER_SOCKET"}
    )
    environment["ADB_VENDOR_KEYS"] = str(tmp_path / "child-adbkey")
    environment["PYTHONPATH"] = (
        str(Path(__file__).resolve().parents[3]) + os.pathsep + environment.get("PYTHONPATH", "")
    )
    script = """
import asyncio, os, socket
from unittest.mock import patch
def no_network(*args, **kwargs):
    raise BaseException(f"Unexpected child network call: {args!r}")
socket.socket.connect = socket.socket.connect_ex = no_network
socket.create_connection = socket.getaddrinfo = no_network
from artemis.runtime.adb_endpoint import local_adb_server_control_allowed
assert local_adb_server_control_allowed()
from artemis.core.diagnostics.engine import ReadinessEngine
from pathlib import Path
from artemis.core.diagnostics import adb_keys
original_key_paths = adb_keys.get_adb_key_paths
def guarded_key_paths():
    paths = original_key_paths()
    if any(not path.resolve().is_relative_to(Path(os.environ['TMPDIR']).parent.resolve()) for path in paths):
        raise BaseException(f"Unexpected child ADB key paths: {paths!r}")
    return paths
adb_keys.get_adb_key_paths = guarded_key_paths
assert os.environ['ADB_SERVER_SOCKET'] == 'tcp:127.0.0.1:5037'
assert local_adb_server_control_allowed()
with patch('subprocess.run') as run:
    run.return_value.returncode = 0
    assert not asyncio.run(ReadinessEngine().restart_adb_server()).get('skipped')
    assert [c.args[0][1] for c in run.call_args_list] == ['kill-server', 'start-server']
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=environment,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
@pytest.mark.parametrize("environment", REMOTE_ENV)
async def test_local_then_remote_lifecycle_never_controls_shared_server(
    monkeypatch, tmp_path, environment
):
    # The local-to-remote transition catches the original all-users regression.
    assert local_adb_server_control_allowed()
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    assert not local_adb_server_control_allowed()
    private, public = tmp_path / "adbkey", tmp_path / "adbkey.pub"
    private.write_bytes(b"")
    monkeypatch.setattr(adb_keys, "get_adb_key_paths", lambda: (private, public))
    with (
        patch("subprocess.run") as run,
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as spawn,
    ):
        assert adb_keys.heal_adb_keys(adb_path="adb")["skipped"]
        assert (await ReadinessEngine().restart_adb_server())["skipped"]
        await DevicePool()._start_adb_server(1)
    run.assert_not_called()
    spawn.assert_not_called()
    from artemis.core.diagnostics.device_smoke import fix_for_error

    assert not re.search(
        r"kill-server|start-server|restart|auto[- ]?heal",
        str(fix_for_error("offline", "wanted")),
        re.I,
    )
    assert not ReadinessEngine._crashed_probe_result(AdbDeviceProbe(), TimeoutError()).actions


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["missing", "disappeared"])
async def test_http_policy_rejections_use_envelope_and_keep_legacy_errors(monkeypatch, reason):
    failure = ValueError("requested device disappeared")
    serial = None if reason == "missing" else "wanted"
    with (
        patch.object(device_pool, "validate_explicit_serial_async", return_value=None),
        patch.object(
            tasks.readiness_engine,
            "run_device_submission_probe",
            side_effect=failure if reason == "disappeared" else None,
            return_value=None,
        ) as probe,
        patch.object(
            tasks.task_queue_service, "enqueue_tasks", return_value={"status": "queued"}
        ) as enqueue,
    ):
        if reason == "disappeared":
            with pytest.raises(ValueError) as error:
                await tasks.run_task(RunRequest(goal="Goal", device_serial=serial))
            assert error.value is failure
        else:
            assert (await tasks.run_task(RunRequest(goal="Goal")))["status"] == "queued"
        enqueue.reset_mock()
        probe.reset_mock()
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
        result = await tasks.run_task(RunRequest(goal="Goal", device_serial=serial))
        assert result["status"] == "rejected" and result["error"]
        assert result["tasks"] == [] and result["enqueued_count"] == 0
        enqueue.assert_not_called()
        if reason == "missing":
            probe.assert_not_called()
        else:
            assert result["error"] == str(failure)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "error", ["ARTEMIS_REQUIRE_SERIAL is set: pass device_serial", "requested device disappeared"]
)
def test_cli_daemon_rejection_is_terminal(monkeypatch, strict, error):
    from artemis.interfaces.cli.commands import run as cli

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with (
        patch.object(cli, "ensure_video_recording_available"),
        patch("artemis.runtime.ensure_daemon_running", return_value=(True, "http://unused")),
        patch(
            "artemis.runtime.submit_task_to_daemon",
            return_value={"status": "rejected", "reason": "serial_required", "error": error},
        ),
        patch.object(cli, "execute_task", new_callable=AsyncMock) as execute,
        patch.object(cli, "display_local_device_status") as display,
    ):
        with pytest.raises(SystemExit) as failure:
            cli.run_command("Goal", device_serial="wanted")
    assert failure.value.code == 1
    execute.assert_not_called()
    display.assert_not_called()


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("backend", ["auto", "uiautomator"])
def test_doctor_never_selects_helper_target_in_strict_mode(monkeypatch, count, backend):
    from artemis.interfaces.cli.commands import doctor
    from artemis.runtime.helper_manager import helper_manager

    devices = [{"serial": f"foreign-{n}", "state": "device"} for n in range(count)]
    results = [adb_probe(devices, ProbeStatus.SKIPPED)]
    with (
        patch(
            "artemis.clients.screen_client_factory.resolve_backend",
            return_value=SimpleNamespace(value=backend),
        ),
        patch.object(
            helper_manager,
            "status",
            return_value={
                "installed": False,
                "enabled": False,
                "outdated": False,
                "reachable": False,
            },
        ) as status,
    ):
        legacy = doctor._helper_row(results)
        assert (legacy is not None) == (count == 1 and backend != "uiautomator")
        assert status.call_count == int(count == 1 and backend != "uiautomator")
        status.reset_mock()
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
        row = doctor._helper_row(results)
        assert row is not None and row.status == "skipped"
        assert REQUIRE_SERIAL_MESSAGE in row.detail
        status.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("summary", ["Device Locked", "Lock State Unknown"])
async def test_strict_device_readiness_refusal_uses_rejected_envelope(monkeypatch, summary):
    from fastapi import HTTPException

    probe = adb_probe().model_copy(
        update={"summary": summary, "metadata": {"active_device": {"serial": "wanted"}}}
    )
    with (
        patch.object(device_pool, "validate_explicit_serial_async", return_value=None),
        patch.object(tasks.readiness_engine, "run_device_submission_probe", return_value=probe),
        patch.object(tasks.task_queue_service, "enqueue_tasks", new_callable=AsyncMock) as enqueue,
    ):
        with pytest.raises(HTTPException) as legacy:
            await tasks.run_task(RunRequest(goal="Goal", device_serial="wanted"))
        assert legacy.value.status_code == 409
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
        result = await tasks.run_task(RunRequest(goal="Goal", device_serial="wanted"))
        assert result["status"] == "rejected" and "wanted" in result["error"]
        enqueue.assert_not_called()


@pytest.mark.parametrize(
    "name", ["ANDROID_ADB_SERVER_ADDRESS", "ANDROID_ADB_SERVER_HOST", "ADB_HOST"]
)
@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_each_host_alias_accepts_loopback_and_rejects_remote(monkeypatch, name, host):
    monkeypatch.setenv(name, host)
    assert local_adb_server_control_allowed()
    monkeypatch.setenv(name, "10.0.0.5")
    assert not local_adb_server_control_allowed()


@pytest.mark.parametrize("name", ["ANDROID_ADB_SERVER_PORT", "ADB_PORT"])
@pytest.mark.parametrize("port", ["15037", "0", "bad"])
def test_each_port_alias_rejects_nondefault_even_with_local_socket(monkeypatch, name, port):
    assert local_adb_server_control_allowed()
    monkeypatch.setenv(name, port)
    assert not local_adb_server_control_allowed()


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["missing", "disappeared"])
async def test_daemon_rejection_reaches_mcp_and_fails_trace_without_spawn(monkeypatch, reason):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    serial = None if reason == "missing" else "wanted"
    with (
        patch.object(device_pool, "validate_explicit_serial_async", return_value=None),
        patch.object(
            tasks.readiness_engine,
            "run_device_submission_probe",
            side_effect=ValueError("device disappeared"),
        ),
    ):
        rejection = await tasks.run_task(RunRequest(goal="Goal", device_serial=serial))
    response = MagicMock(status=200)
    response.read.return_value = json.dumps(rejection).encode()
    # The daemon may require a serial even when the MCP client's env does not.
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "0")
    with (
        patch.object(task_runner, "ensure_daemon_running", return_value=(True, "http://unused")),
        patch.object(task_runner, "_validate_device_serial", return_value=None),
        patch("urllib.request.urlopen") as urlopen,
        patch.object(task_runner.DeviceExecutionLock, "reserve") as reserve,
        patch.object(task_runner.subprocess, "Popen") as spawn,
    ):
        urlopen.return_value.__enter__.return_value = response
        result = task_runner.mobile_run_task("Goal", device_serial=serial)
    assert result["status"] == "failed" and result["error"] == rejection["error"]
    stored = trace_store.read_status(result["trace_id"])
    assert stored["status"] == "failed" and not stored.get("pid")
    reserve.assert_not_called()
    spawn.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("second_target", [None, "foreign"])
@pytest.mark.parametrize("overlap", [False, True])
async def test_strict_readiness_reports_do_not_share_cache_or_coalescing(
    monkeypatch, second_target, overlap
):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    engine = ReadinessEngine()
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def probe():
        target = diagnostic_serial.get()
        calls.append(target)
        if overlap and target == "wanted":
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=2)
        result = adb_probe()
        result.metadata["target"] = target
        return result

    engine._probes = {
        "android_adb": SimpleNamespace(
            probe_id="android_adb", probe=probe, category=ProbeCategory.DEVICE
        )
    }
    with diagnostic_target("wanted"):
        first = asyncio.create_task(engine.run_all())
    if overlap:
        await asyncio.wait_for(entered.wait(), timeout=1)
        with diagnostic_target(second_target):
            second = asyncio.create_task(engine.run_all(force_refresh=True))
        await asyncio.sleep(0)
        assert engine._report_lock.locked()
        release.set()
        reports = await asyncio.wait_for(asyncio.gather(first, second), timeout=2)
    else:
        first_report = await asyncio.wait_for(first, timeout=2)
        with diagnostic_target(second_target):
            second_report = await asyncio.wait_for(engine.run_all(), timeout=2)
        reports = [first_report, second_report]
    assert [r.probes[0].metadata["target"] for r in reports] == ["wanted", second_target]
    assert calls == ["wanted", second_target]


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_enrichment_targets_exact_device_with_policy_and_all_ready_without(
    monkeypatch, strict
):
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    probe = AdbDeviceProbe()
    process = MagicMock(returncode=0)
    process.communicate = AsyncMock(
        return_value=(
            b"List of devices attached\nforeign device\nwanted device\noffline offline\n",
            b"",
        )
    )

    async def shell(_adb, _serial, *args):
        return (
            "14"
            if args[0] == "getprop"
            else "Physical size: 1080x2400"
            if args[0] == "wm"
            else "package:com.example.app"
        )

    lock = AsyncMock(return_value=False)
    command = AsyncMock(side_effect=shell)
    monkeypatch.setattr(probe, "_get_dashboard_lock_state", lock)
    monkeypatch.setattr(probe, "_run_adb_shell", command)
    with patch("asyncio.create_subprocess_exec", return_value=process), diagnostic_target("wanted"):
        devices = await probe._parse_adb_devices("adb")
        # Repeat covers cached enrichment and a fresh lock check on the same target.
        await probe._parse_adb_devices("adb")
    targets = {"wanted"} if strict else {"foreign", "wanted"}
    assert {call.args[1] for call in lock.call_args_list} == targets
    assert {call.args[1] for call in command.call_args_list} == targets
    assert len(command.call_args_list) == 3 * len(targets)
    assert len(lock.call_args_list) == 2 * len(targets)
    for device in devices:
        if device.serial in targets:
            assert device.is_locked is False
            assert device.android_version == "14"
            assert device.installed_packages == ["com.example.app"]
        else:
            assert device.is_locked is None and device.android_version is None
            assert device.installed_packages == []


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_sdk_cloud_binding_uses_config_only_in_strict_mode(monkeypatch, strict):
    from third_party.mobile_use.sdk.agent import AgentBase
    from artemis.context import DevicePlatform

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    monkeypatch.setenv("ARTEMIS_CLOUD_MODE", "1")
    monkeypatch.setenv("ADB_DEVICE_SERIAL", "foreign")
    cloud = SimpleNamespace(RemoteAdbClient=MagicMock(), RemoteUIAutomatorClient=MagicMock())
    agent = AgentBase()
    agent._config = SimpleNamespace(device_id="wanted", device_platform=DevicePlatform.ANDROID)
    agent._session_id = None
    agent._initialized = False
    agent._get_device_context = AsyncMock(
        side_effect=lambda **kw: SimpleNamespace(device_id=kw["device_id"], to_str=lambda: "device")
    )
    agent._prewarm_llm_connections = AsyncMock()
    with (
        patch.dict(sys.modules, {"cloud_service.virtualization": cloud}),
        patch("third_party.mobile_use.sdk.agent.publish_startup_progress"),
    ):
        assert await agent.init()
        await asyncio.sleep(0)
    expected = "wanted" if strict else "foreign"
    assert cloud.RemoteUIAutomatorClient.call_args.kwargs["device_id"] == expected
    assert agent._get_device_context.call_args.kwargs["device_id"] == expected
    assert agent._device_context.device_id == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_observer_explicit_policy_and_legacy_env_target(monkeypatch, strict):
    from artemis.mcp import adb_server
    from mcp_server.tools import device_state

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    monkeypatch.setenv("ARTEMIS_DEVICE_ID", "foreign")
    foreign, wanted = MagicMock(), MagicMock()
    for controller in [foreign, wanted]:
        controller.get_screen_data = AsyncMock(return_value=SimpleNamespace(base64="", elements=[]))
    monkeypatch.setattr(adb_server, "_CONTROLLERS", {"foreign": foreign, "wanted": wanted})
    monkeypatch.setattr(adb_server, "_GLOBAL_CONTROLLER", foreign)
    result = await device_state.mobile_get_device_state("invalid")
    if strict:
        assert REQUIRE_SERIAL_MESSAGE in result
        foreign.get_screen_data.assert_not_called()
    else:
        assert "Invalid view_type" in result
        foreign.get_screen_data.assert_awaited_once()
    assert adb_server._get_controller("wanted") is wanted
    await device_state.mobile_get_device_state("invalid", device_serial="wanted")
    wanted.get_screen_data.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_diagnose_device_probe_and_helper_selection_policy(monkeypatch, strict):
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    result = adb_probe([{"serial": "foreign", "state": "device"}])
    monkeypatch.setattr(diagnose, "_hierarchy_backend", lambda: "helper")
    monkeypatch.setattr(diagnose, "_task_state", lambda: {"active": []})
    monkeypatch.setattr(diagnose, "_emulator_status", lambda: {})
    with (
        patch.object(diagnose, "_device_smoke_test", return_value={"ok": True}) as smoke,
        patch.object(
            diagnose,
            "_helper_status",
            return_value={"installed": False, "bundled_apk_present": True},
        ) as status,
        patch.object(
            diagnose.helper_manager,
            "provision",
            return_value=SimpleNamespace(
                action="installed",
                installed_version=1,
                bundled_version=1,
                enabled=True,
                error=None,
                ok=True,
            ),
        ) as provision,
    ):
        extras = await diagnose._run_extras(
            [result],
            requested_device=None,
            launch_avd=None,
            verify_credentials=False,
            probe_device=True,
        )
        fix = diagnose._helper_fix(result, None)
        if strict:
            assert extras["device_probe"]["skipped"] and extras["accessibility_helper"] is None
            assert fix["skipped"]
            smoke.assert_not_called()
            status.assert_not_called()
            provision.assert_not_called()
            extras = await diagnose._run_extras(
                [result],
                requested_device="foreign",
                launch_avd=None,
                verify_credentials=False,
                probe_device=True,
            )
            diagnose._helper_fix(result, "foreign")
        assert extras["device_probe"]["ok"]
        smoke.assert_awaited_once_with("foreign")
        provision.assert_called_once_with("foreign")
        assert all(call.args == ("foreign",) for call in status.call_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_queue_selection_policy_and_explicit_binding(monkeypatch, strict):
    from apps.admin_console.core.state import state

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    monkeypatch.setattr(state, "queue_items", [])
    with (
        patch.object(TaskQueueService, "ensure_worker_running"),
        patch.object(TaskQueueService, "_find_duplicate_submission", return_value=None),
        patch.object(TaskQueueService, "_broadcast_startup_progress"),
        patch.object(device_pool, "validate_explicit_serial_async", return_value=None),
        patch.object(device_pool, "select_device_async", return_value="foreign") as pick,
        patch(
            "artemis.runtime.device_lock.DeviceExecutionLock.reserve", return_value="ticket"
        ) as reserve,
    ):
        result = await TaskQueueService.enqueue_tasks(["Goal"])
        if strict:
            assert result["status"] == "rejected" and state.queue_items == []
            pick.assert_not_called()
            reserve.assert_not_called()
        else:
            assert result["tasks"][0]["device_serial"] == "foreign"
            assert reserve.call_args.kwargs["device_id"] == "foreign"
        result = await TaskQueueService.enqueue_tasks(["Explicit"], device_serial="wanted")
        assert result["tasks"][0]["device_serial"] == "wanted"
        assert reserve.call_args.kwargs["device_id"] == "wanted"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["select_device", "select_device_async", "_pick_device"])
@pytest.mark.parametrize("strict", [False, True])
async def test_pool_selectors_policy_and_explicit_missing_neighbor(monkeypatch, strict, method):
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    pool = DevicePool()
    devices = [
        DeviceStatus(serial="foreign", state="device"),
        DeviceStatus(serial="wanted", state="device"),
    ]
    monkeypatch.setattr(pool, "list_devices", lambda: devices)
    monkeypatch.setattr(pool, "list_devices_async", AsyncMock(return_value=devices))

    async def choose(serial):
        value = (
            pool._pick_device(devices, serial)
            if method == "_pick_device"
            else getattr(pool, method)(serial)
        )
        return await value if asyncio.iscoroutine(value) else value

    if strict:
        with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL"):
            await choose(None)
        with pytest.raises(ValueError, match="not connected"):
            await choose("absent")
    else:
        assert await choose(None) == "foreign"
        assert await choose("absent") == "absent"
    assert await choose("wanted") == "wanted"


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("requested", [None, "absent"])
async def test_background_selection_policy_and_legacy_binding(monkeypatch, strict, requested):
    from mcp_server.background import task_runner as background

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    agent = MagicMock()
    agent._device_context = SimpleNamespace(device_id="foreign")
    agent.run_task = AsyncMock(return_value="done")
    agent.clean = AsyncMock()
    monkeypatch.setattr(background.device_utils, "resolve_adb_path", lambda: "adb")
    monkeypatch.setattr(
        background.device_utils, "get_connected_devices", lambda _: ["foreign", "wanted"]
    )
    monkeypatch.setattr(device_pool, "select_device", lambda: "foreign")
    monkeypatch.setattr(background, "resolve_profile_file", lambda: None)
    monkeypatch.setattr(background, "_initialize_agent", AsyncMock())
    monkeypatch.setattr(background, "notify", MagicMock())
    with (
        patch("artemis.sdk.builders.Builders", MagicMock()) as builders,
        patch("artemis.sdk.Agent", return_value=agent),
        patch("artemis.sdk.types.AgentProfile", MagicMock()),
        patch("artemis.config.initialize_llm_config", return_value=MagicMock()),
    ):
        trace_store.init_trace(
            trace_id="auto",
            task_desc="Goal",
            model="Pro",
            conversation_id="",
            device_serial=requested,
        )
        if strict and requested is None:
            with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL"):
                await background.run_task("auto", "Goal", "Pro", "")
            agent.run_task.assert_not_called()
        else:
            await background.run_task("auto", "Goal", "Pro", "", device_serial=requested)
            if strict:
                assert trace_store.read_status("auto")["status"] == "failed"
                agent.run_task.assert_not_called()
            else:
                assert trace_store.read_status("auto")["status"] == "completed"
                assert trace_store.read_status("auto")["device_serial"] == "foreign"
                assert (
                    builders.AgentConfig.with_default_profile.return_value.for_device.call_args.args[
                        1
                    ]
                    == (requested or "foreign")
                )
        agent.run_task.reset_mock()
        agent._device_context.device_id = "wanted"
        trace_store.init_trace(
            trace_id="explicit",
            task_desc="Goal",
            model="Pro",
            conversation_id="",
            device_serial="wanted",
        )
        await background.run_task("explicit", "Goal", "Pro", "", device_serial="wanted")
        agent.run_task.assert_awaited_once()
        assert (
            builders.AgentConfig.with_default_profile.return_value.for_device.call_args.args[1]
            == "wanted"
        )
        assert trace_store.read_status("explicit")["device_serial"] == "wanted"


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_stream_endpoints_and_service_policy_on_off(monkeypatch, strict):
    from fastapi import HTTPException
    from apps.admin_console.routers import stream
    from apps.admin_console.services.device_stream_service import DeviceStreamService

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    process = SimpleNamespace(
        communicate=AsyncMock(return_value=(b"List of devices attached\nforeign device\n", b""))
    )
    with (
        patch("apps.admin_console.services.device_stream_service.find_adb", return_value="adb"),
        patch("asyncio.create_subprocess_exec", return_value=process) as spawn,
    ):
        if strict:
            with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL"):
                await DeviceStreamService().get_device_serial()
            spawn.assert_not_called()
        else:
            assert await DeviceStreamService().get_device_serial() == "foreign"
    with (
        patch.object(
            stream.device_stream_service, "get_device_serial", return_value="foreign"
        ) as select,
        patch.object(
            stream.device_stream_service, "mjpeg_frame_generator", return_value=iter([])
        ) as frames,
    ):
        if strict:
            for call in [stream.stream_device_live, stream.get_device_stream_state]:
                with pytest.raises(HTTPException) as error:
                    await call()
                assert error.value.status_code == 400
            select.assert_not_called()
            frames.assert_not_called()
        else:
            assert (await stream.stream_device_live()).status_code == 200
            body = json.loads((await stream.get_device_stream_state()).body)
            assert body["connected"] and body["serial"] == "foreign"


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_emulator_launch_stop_policy_on_off(monkeypatch, strict):
    from artemis.core.diagnostics.emulator_manager import emulator_manager

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with (
        patch.object(
            emulator_manager,
            "launch",
            return_value=SimpleNamespace(model_dump=lambda: {"status": "starting"}),
        ) as launch,
        patch.object(emulator_manager, "stop", return_value={"status": "stopped"}) as stop,
    ):
        engine = ReadinessEngine()
        started, stopped = await engine.launch_emulator("AVD"), await engine.stop_emulator()
        if strict:
            assert started["skipped"] and stopped["skipped"]
            launch.assert_not_called()
            stop.assert_not_called()
        else:
            assert started["status"] == "starting" and stopped["status"] == "stopped"
            launch.assert_awaited_once_with("AVD")
            stop.assert_awaited_once()


@pytest.mark.parametrize("strict", [False, True])
def test_awake_discovery_policy_on_off(monkeypatch, strict):
    module = importlib.import_module("artemis.runtime.awake_service")
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    monkeypatch.setenv("ARTEMIS_DEVICE_ID", "foreign")
    monkeypatch.setattr(module, "_awake_enabled", lambda: True)
    client = MagicMock()
    client.device_list.return_value = [
        SimpleNamespace(serial="foreign"),
        SimpleNamespace(serial="wanted"),
    ]
    with (
        patch.object(module, "AdbClient", return_value=client),
        patch.object(device_pool, "get_claimed_serials", return_value={"wanted"}),
    ):
        assert module._discover_connected_device_ids() == (["wanted"] if strict else ["foreign"])


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_sdk_first_device_fallback_policy_on_off(monkeypatch, strict):
    from third_party.mobile_use.sdk.agent import AgentBase
    from artemis.context import DevicePlatform

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    agent = AgentBase()
    agent._config = SimpleNamespace(device_id=None, device_platform=None)
    agent._session_id = None
    agent._initialized = False
    agent._init_clients = MagicMock()
    agent._get_device_context = AsyncMock(return_value=MagicMock())
    agent._prewarm_llm_connections = AsyncMock()
    with (
        patch("third_party.mobile_use.sdk.agent.which", return_value="adb"),
        patch(
            "third_party.mobile_use.sdk.agent.get_first_device",
            return_value=("foreign", DevicePlatform.ANDROID, None),
        ) as first,
        patch("third_party.mobile_use.sdk.agent.publish_startup_progress"),
    ):
        if strict:
            with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL"):
                await agent.init()
            first.assert_not_called()
            agent._init_clients.assert_not_called()
        else:
            assert await agent.init()
            await asyncio.sleep(0)
            first.assert_called_once()
            assert agent._init_clients.call_args.kwargs["device_id"] == "foreign"


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("source", ["argument", "env", "settings"])
def test_cli_serial_sources_are_explicit_only_when_policy_enabled(monkeypatch, strict, source):
    from artemis.interfaces.cli.commands import run as cli

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    argument = "wanted" if source == "argument" else None
    monkeypatch.setenv("ADB_DEVICE_SERIAL", "wanted" if source == "env" else "foreign")
    monkeypatch.setattr(settings, "ADB_DEVICE_SERIAL", "wanted" if source == "settings" else None)
    with (
        patch.object(cli, "ensure_video_recording_available"),
        patch("artemis.runtime.ensure_daemon_running", return_value=(True, "http://unused")),
        patch("artemis.runtime.submit_task_to_daemon", return_value={"tasks": [{}]}) as submit,
        patch("artemis.runtime.wait_for_daemon_task", return_value={"status": "completed"}),
    ):
        cli.run_command("Goal", device_serial=argument)
    assert submit.call_args.kwargs["device_serial"] == ("wanted" if strict else argument)


@pytest.mark.asyncio
@pytest.mark.parametrize("corrupted", [False, True])
async def test_probe_restart_advice_local_then_remote(monkeypatch, tmp_path, corrupted):
    private, public = tmp_path / "key", tmp_path / "key.pub"
    if corrupted:
        private.write_bytes(b"")
    monkeypatch.setattr(adb_keys, "get_adb_key_paths", lambda: (private, public))
    probe = AdbDeviceProbe()
    monkeypatch.setattr(probe, "_locate_adb", lambda: "adb")
    monkeypatch.setattr(probe, "_locate_emulator", lambda: None)
    monkeypatch.setattr(probe, "_list_installed_avds", lambda _: [])
    monkeypatch.setattr(probe, "_get_adb_version", AsyncMock(return_value="adb"))
    monkeypatch.setattr(
        probe,
        "_parse_adb_devices",
        AsyncMock(return_value=[DeviceInfo(serial="wanted", state="unauthorized")]),
    )
    assert "kill-server" in str((await probe.probe()).actions)
    monkeypatch.setenv("ANDROID_ADB_SERVER_ADDRESS", "10.0.0.5")
    assert not re.search(
        r"kill-server|start-server|restart|auto[- ]?heal", str((await probe.probe()).actions), re.I
    )


@pytest.mark.parametrize("configured", [{"ADB_HOST": "remote.example"}, {"ADB_PORT": 15037}])
def test_configured_endpoint_still_protects_lifecycle(monkeypatch, configured):
    assert local_adb_server_control_allowed()
    for key, value in configured.items():
        monkeypatch.setattr(settings, key, value)
    assert not local_adb_server_control_allowed()


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_smoke_observer_policy_on_off(monkeypatch, strict):
    from artemis.core.diagnostics import device_smoke

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    monkeypatch.setattr(device_smoke, "_find_busy_owner", lambda _: None)
    with patch(
        "artemis.mcp.adb_server._get_controller", side_effect=RuntimeError("observer reached")
    ) as controller:
        result = await device_smoke.smoke_test_device()
        if strict:
            assert result["skipped"] and REQUIRE_SERIAL_MESSAGE in result["error"]
            controller.assert_not_called()
        else:
            assert "observer reached" in result["error"]
            controller.assert_called_once_with(device_serial=None)
        controller.reset_mock()
        result = await device_smoke.smoke_test_device("wanted")
        assert "observer reached" in result["error"]
        controller.assert_called_once_with(device_serial="wanted")


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_submission_probe_fallback_policy_on_off(monkeypatch, strict):
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    probe = AdbDeviceProbe()
    monkeypatch.setattr(
        "artemis.core.diagnostics.probes.adb_probe.toolchain.resolve", lambda _: "adb"
    )
    monkeypatch.setattr(
        probe,
        "_get_device_states",
        AsyncMock(return_value=[("wanted", "device"), ("foreign", "device")]),
    )
    lock = AsyncMock(side_effect=lambda _, serial, **kw: serial == "wanted")
    monkeypatch.setattr(probe, "_get_confirmed_device_lock_state", lock)
    result = await probe.probe_submission_readiness("wanted")
    # An explicitly requested device is judged on its own in both modes.
    assert result.metadata["active_device"]["serial"] == "wanted"
    assert result.summary == "Device Locked"
    assert [call.args[1] for call in lock.call_args_list] == ["wanted"]


@pytest.mark.parametrize("kind", ["connect", "connect_ex", "create_connection", "urlopen"])
def test_fixture_rejects_real_network(kind):
    if kind in ["connect", "connect_ex"]:
        with socket.socket() as connection:
            call = getattr(connection, kind)
            assert call.__name__ == "no_network"
            with pytest.raises(pytest.fail.Exception, match="Unexpected real network"):
                call(("127.0.0.1", 8000))
    else:
        call = socket.create_connection if kind == "create_connection" else urllib.request.urlopen
        assert call.__name__ == "no_network"
        with pytest.raises(pytest.fail.Exception, match="Unexpected real network"):
            call(
                ("127.0.0.1", 8000)
                if kind == "create_connection"
                else "http://127.0.0.1:8000/api/status"
            )


@pytest.mark.parametrize("location", ["inside", "outside"])
def test_adb_key_path_guard_confines_resolution(monkeypatch, tmp_path, location):
    if location == "inside":
        assert all(
            path.resolve().is_relative_to(tmp_path.resolve())
            for path in adb_keys.get_adb_key_paths()
        )
    else:
        monkeypatch.setenv("ADB_VENDOR_KEYS", str(tmp_path.parent / "outside-adbkey"))
        with pytest.raises(pytest.fail.Exception, match="ADB key paths outside tmp_path"):
            adb_keys.get_adb_key_paths()


@pytest.mark.parametrize(
    "key", ["ADB_HOST", "ADB_PORT", "ADB_SERVER_SOCKET", "ARTEMIS_ADB_ENDPOINT_ID"]
)
@pytest.mark.parametrize("initially_absent", [False, True])
def test_endpoint_activation_fixture_restores_every_environment_key(
    monkeypatch, tmp_path, key, initially_absent
):
    import os
    from artemis.core.diagnostics.adb_server_connection import AdbServerConnectionManager
    from artemis.runtime.adb_endpoint import AdbEndpoint

    monkeypatch.setenv(key, "original-endpoint")
    if initially_absent:
        monkeypatch.delenv(key)
    keys = ["ADB_HOST", "ADB_PORT", "ADB_SERVER_SOCKET", "ARTEMIS_ADB_ENDPOINT_ID"]
    before = {name: os.environ.get(name) for name in keys}
    with pytest.MonkeyPatch.context() as scoped:
        local_environment.__wrapped__(scoped, tmp_path)
        AdbServerConnectionManager._activate(AdbEndpoint.create("127.0.0.1", 15037))
    assert {name: os.environ.get(name) for name in keys} == before
    if initially_absent:
        assert key not in os.environ


@pytest.mark.parametrize(
    "key", ["ADB_HOST", "ADB_PORT", "ADB_SERVER_SOCKET", "ARTEMIS_ADB_ENDPOINT_ID"]
)
@pytest.mark.parametrize("initially_absent", [False, True])
def test_common_adb_fixture_restores_endpoint_environment(
    monkeypatch, tmp_path, request, key, initially_absent
):
    monkeypatch.setenv(key, "original-endpoint")
    if initially_absent:
        monkeypatch.delenv(key)
    keys = ["ADB_HOST", "ADB_PORT", "ADB_SERVER_SOCKET", "ARTEMIS_ADB_ENDPOINT_ID"]
    before = {name: os.environ.get(name) for name in keys}
    fixture = request._get_active_fixturedef("_isolate_adb_keys").func
    with pytest.MonkeyPatch.context() as scoped:
        fixture(scoped, tmp_path)
        AdbEndpoint.create("127.0.0.1", 15037).apply_to_environment()
    assert {name: os.environ.get(name) for name in keys} == before
    if initially_absent:
        assert key not in os.environ


@pytest.mark.parametrize("key", ["ARTEMIS_DAEMON_PORT", "ARTEMIS_IPC_PORT"])
@pytest.mark.parametrize("initially_absent", [False, True])
def test_common_daemon_fixture_restores_missing_and_present_keys(
    monkeypatch, request, key, initially_absent
):
    monkeypatch.setenv(key, "8007")
    if initially_absent:
        monkeypatch.delenv(key)
    before = os.environ.get(key)
    fixture = request._get_active_fixturedef("_isolate_daemon_environment").func
    with pytest.MonkeyPatch.context() as scoped:
        fixture(scoped)
        os.environ[key] = "8008"
    assert os.environ.get(key) == before
    if initially_absent:
        assert key not in os.environ


@pytest.mark.asyncio
async def test_stop_before_enqueue_cancels_the_late_submission(monkeypatch):
    """Ctrl+C while /api/run still probes: the stop finds no task, the enqueue must not win."""
    from apps.admin_console.core.state import state

    monkeypatch.setattr(state, "queue_items", [])
    monkeypatch.setattr(TaskQueueService, "_cancelled_sessions", {})
    with (
        patch.object(TaskQueueService, "ensure_worker_running"),
        patch.object(TaskQueueService, "_find_duplicate_submission", return_value=None),
        patch.object(TaskQueueService, "_broadcast_startup_progress"),
        patch.object(TaskQueueService, "_stop_targeted_task", return_value=False),
        patch.object(device_pool, "validate_explicit_serial_async", return_value=None),
        patch("artemis.runtime.device_lock.DeviceExecutionLock.reserve", return_value="ticket"),
    ):
        assert TaskQueueService.stop_tasks(session_id="sid-1") is False

        late = await TaskQueueService.enqueue_tasks(
            ["Goal"], device_serial="wanted", session_id="sid-1"
        )
        other = await TaskQueueService.enqueue_tasks(
            ["Goal"], device_serial="wanted", session_id="sid-2"
        )
        legacy = await TaskQueueService.enqueue_tasks(["Goal"], device_serial="wanted")

    assert late["status"] == "cancelled" and late["tasks"] == []
    assert other["tasks"] and legacy["tasks"]
    assert [t["session_id"] for t in state.queue_items][0] == other["tasks"][0]["session_id"]
    assert len(state.queue_items) == 2


@pytest.mark.parametrize("during", ["validation", "selection"])
@pytest.mark.asyncio
async def test_stop_arriving_during_an_await_inside_enqueue_still_cancels(monkeypatch, during):
    """The cancel check must sit after the last await, in the section that appends."""
    from apps.admin_console.core.state import state

    monkeypatch.setattr(state, "queue_items", [])
    monkeypatch.setattr(TaskQueueService, "_cancelled_sessions", {})

    async def stop_meanwhile(*args, **kwargs):
        TaskQueueService.stop_tasks(session_id="sid-1")
        return None if during == "validation" else "picked"

    with (
        patch.object(TaskQueueService, "ensure_worker_running"),
        patch.object(TaskQueueService, "_find_duplicate_submission", return_value=None),
        patch.object(TaskQueueService, "_broadcast_startup_progress"),
        patch.object(TaskQueueService, "_stop_targeted_task", return_value=False),
        patch.object(
            device_pool,
            "validate_explicit_serial_async",
            side_effect=stop_meanwhile if during == "validation" else None,
            return_value=None,
        ),
        patch.object(
            device_pool,
            "select_device_async",
            side_effect=stop_meanwhile if during == "selection" else None,
            return_value="picked",
        ),
        patch("artemis.runtime.device_lock.DeviceExecutionLock.reserve", return_value="ticket"),
    ):
        result = await TaskQueueService.enqueue_tasks(
            ["Goal"],
            device_serial="wanted" if during == "validation" else None,
            session_id="sid-1",
        )

    assert result["status"] == "cancelled"
    assert state.queue_items == []


def test_cancelled_session_is_remembered_exactly_as_sent(monkeypatch):
    monkeypatch.setattr(TaskQueueService, "_cancelled_sessions", {})
    monkeypatch.setattr(TaskQueueService, "_stop_targeted_task", lambda *a: False)
    TaskQueueService.stop_tasks(session_id="test-id")
    assert TaskQueueService._was_cancelled_before_enqueue("test-id") is True
    assert TaskQueueService._was_cancelled_before_enqueue("test-id ") is False


def test_cancelled_session_memory_is_bounded(monkeypatch):
    monkeypatch.setattr(TaskQueueService, "_cancelled_sessions", {})
    monkeypatch.setattr(TaskQueueService, "_CANCELLED_SESSION_MAX", 3)
    for n in range(5):
        TaskQueueService._remember_cancelled_session(f"s{n}")
    assert list(TaskQueueService._cancelled_sessions) == ["s2", "s3", "s4"]
    # Age is measured in seconds on the monotonic clock: just inside and just past the TTL.
    stamp = TaskQueueService._cancelled_sessions["s4"]
    ttl = TaskQueueService._CANCELLED_SESSION_TTL_SECONDS
    clock = {"now": stamp + ttl - 1}
    monkeypatch.setattr(
        "apps.admin_console.services.task_queue_service.time.monotonic", lambda: clock["now"]
    )
    assert TaskQueueService._was_cancelled_before_enqueue("s4") is True
    clock["now"] = stamp + ttl + 1
    assert TaskQueueService._was_cancelled_before_enqueue("s4") is False
    assert TaskQueueService._cancelled_sessions == {}
