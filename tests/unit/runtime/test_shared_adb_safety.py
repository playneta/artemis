"""Shared-server regressions: no real ADB, devices, daemon HTTP, or task processes."""

import asyncio
import socket
import urllib.request
import importlib
import os
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from artemis.config import settings
from artemis.core.diagnostics import adb_keys
from artemis.core.diagnostics.engine import ReadinessEngine
from artemis.core.diagnostics.probes.adb_probe import AdbDeviceProbe
from artemis.core.diagnostics.schema import DeviceInfo, ProbeCategory, ProbeResult, ProbeStatus
from artemis.runtime import device_pool, trace_store
from artemis.runtime.device_pool import DevicePool, DeviceStatus
from apps.admin_console.routers import tasks
from apps.admin_console.schemas.task_schema import RunRequest
from apps.admin_console.services.task_queue_service import TaskQueueService
from mcp_server.background import task_runner as background
from mcp_server.tools import diagnose, device_state, task_runner

MISSING = [None, "", "  ", "pending", "any", "default-device", " Pending "]
REMOTE = [
    {"ADB_SERVER_SOCKET": "tcp:127.0.0.1:15037"},
    {"ANDROID_ADB_SERVER_ADDRESS": "10.0.0.5"},
    {"ADB_SERVER_SOCKET": "tcp:15037"},
    {"ADB_SERVER_SOCKET": "localfilesystem:/tmp/shared-adb"},
    {"ANDROID_ADB_SERVER_HOST": "shared.example"},
    {"ANDROID_ADB_SERVER_PORT": "15037"},
    {"ADB_HOST": "shared.example"},
    {"ADB_PORT": "15037"},
    # Conflicting aliases must not permit destructive server control either.
    {"ADB_HOST": "localhost", "ANDROID_ADB_SERVER_HOST": "shared.example"},
    {"ADB_SERVER_SOCKET": "tcp:localhost:5037", "ANDROID_ADB_SERVER_PORT": "15037"},
]


LOCAL_ENV = {
    "ADB_SERVER_SOCKET": "tcp:127.0.0.1:5037",
    "ANDROID_ADB_SERVER_ADDRESS": "127.0.0.1",
    "ANDROID_ADB_SERVER_HOST": "127.0.0.1",
    "ANDROID_ADB_SERVER_PORT": "5037",
    "ADB_HOST": "127.0.0.1",
    "ADB_PORT": "5037",
}


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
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

    for key, value in LOCAL_ENV.items():
        monkeypatch.setenv(key, value)
    for key in (
        "ARTEMIS_REQUIRE_SERIAL",
        "ARTEMIS_STANDALONE",
        "ADB_DEVICE_SERIAL",
        "ARTEMIS_DEVICE_ID",
        "ARTEMIS_CLOUD_MODE",
        "ARTEMIS_ADB_ENDPOINT_ID",
    ):
        monkeypatch.setenv(key, os.environ.get(key, ""))
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(settings, "ADB_HOST", "127.0.0.1")
    monkeypatch.setattr(settings, "ADB_PORT", 5037)
    monkeypatch.setattr(settings, "ADB_DEVICE_SERIAL", None)
    monkeypatch.setattr(trace_store, "TRACES_DIR", str(tmp_path / "traces"))
    monkeypatch.setattr("artemis.runtime.device_lock.get_temp_dir", lambda *_: tmp_path)


@pytest.mark.parametrize("serial", MISSING)
@pytest.mark.parametrize("flag", ["1", "TrUe", "YES"])
def test_mcp_rejects_missing_serial_before_dispatch_or_reservation(monkeypatch, serial, flag):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", flag)
    with (
        patch.object(task_runner, "ensure_daemon_running", return_value=(False, "")) as daemon,
        patch.object(task_runner.trace_store, "init_trace") as init_trace,
        patch.object(task_runner.DeviceExecutionLock, "reserve", return_value="ticket") as reserve,
        patch.object(task_runner.DeviceExecutionLock, "transfer_reservation"),
        patch.object(task_runner.subprocess, "Popen", return_value=MagicMock(pid=123)) as spawn,
        patch.object(task_runner, "_start_spawn_watchdog"),
        patch.object(device_pool, "validate_explicit_serial", return_value=None),
    ):
        with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL is set: pass device_serial"):
            task_runner.mobile_run_task("Do something", device_serial=serial)
    daemon.assert_not_called()
    init_trace.assert_not_called()
    reserve.assert_not_called()
    spawn.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("serial", MISSING)
async def test_http_rejects_missing_serial_before_probe_or_queue(monkeypatch, serial):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with (
        patch.object(
            tasks.readiness_engine, "run_device_submission_probe", new_callable=AsyncMock
        ) as probe,
        patch.object(tasks.task_queue_service, "enqueue_tasks", new_callable=AsyncMock) as enqueue,
        patch.object(device_pool, "validate_explicit_serial_async", return_value=None),
    ):
        result = await tasks.run_task(RunRequest(goal="Goal", device_serial=serial))
    assert result["status"] == "rejected"
    assert "ARTEMIS_REQUIRE_SERIAL" in result["error"]
    probe.assert_not_called()
    enqueue.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("serial", MISSING)
async def test_direct_queue_rejects_missing_serial_before_worker_or_pick(monkeypatch, serial):
    from apps.admin_console.core.state import state

    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    monkeypatch.setattr(state, "queue_items", [])
    with (
        patch.object(TaskQueueService, "ensure_worker_running") as worker,
        patch.object(TaskQueueService, "_reject_unavailable_device", return_value=None),
        patch.object(TaskQueueService, "_find_duplicate_submission", return_value=None),
        patch.object(
            TaskQueueService, "_create_queue_item", return_value={"session_id": "s"}
        ) as create,
        patch.object(TaskQueueService, "_broadcast_startup_progress"),
        patch.object(device_pool, "select_device_async", return_value="foreign") as pick,
    ):
        response = await TaskQueueService.enqueue_tasks(["Goal"], device_serial=serial)
    assert response["status"] == "rejected"
    assert "ARTEMIS_REQUIRE_SERIAL" in response["error"]
    worker.assert_not_called()
    create.assert_not_called()
    pick.assert_not_called()
    assert not state.queue_items


@pytest.mark.asyncio
@pytest.mark.parametrize("serial", MISSING)
async def test_observer_ignores_shared_env_and_cached_default(monkeypatch, serial):
    from artemis.mcp import adb_server

    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    monkeypatch.setenv("ARTEMIS_DEVICE_ID", "foreign")
    monkeypatch.setenv("ADB_DEVICE_SERIAL", "foreign")
    controller = MagicMock()
    controller.get_screen_data = AsyncMock()
    monkeypatch.setattr(
        adb_server,
        "_CONTROLLERS",
        {
            "foreign": controller,
            "pending": controller,
            "any": controller,
            "default-device": controller,
            "  ": controller,
            " Pending ": controller,
        },
    )
    monkeypatch.setattr(adb_server, "_GLOBAL_CONTROLLER", controller)
    with patch.object(adb_server, "AdbClient") as client:
        result = await device_state.mobile_get_device_state("hierarchy", device_serial=serial)
    assert "ARTEMIS_REQUIRE_SERIAL is set: pass device_serial" in result
    client.assert_not_called()
    controller.get_screen_data.assert_not_called()
    wanted_controller = MagicMock()
    monkeypatch.setattr(adb_server, "_CONTROLLERS", {"wanted": wanted_controller})
    assert adb_server._get_controller("wanted") is wanted_controller


@pytest.mark.asyncio
async def test_pool_enforces_explicit_binding_and_preserves_legacy_selection(monkeypatch):
    pool = DevicePool()
    devices = [DeviceStatus(serial="foreign", state="device")]
    with (
        patch.object(pool, "list_devices", return_value=devices),
        patch.object(pool, "list_devices_async", return_value=devices),
    ):
        assert pool.select_device() == "foreign"
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
        with patch.object(pool, "_pick_device") as pick:
            with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL"):
                pool.select_device()
            with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL"):
                await pool.select_device_async()
            pick.assert_not_called()
        assert pool.select_device("foreign") == "foreign"
        with pytest.raises(ValueError, match="not connected"):
            pool.select_device("wanted")


@pytest.mark.parametrize("devices", [None, [], [DeviceStatus(serial="foreign", state="device")]])
def test_explicit_validation_fails_closed_when_strict(monkeypatch, devices):
    pool = DevicePool()
    with patch.object(pool, "try_list_devices", return_value=devices):
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
        with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL"):
            pool.select_device()
        assert pool.validate_explicit_serial("wanted") is not None
        # A known ready serial is still accepted; no other serial substitutes it.
        with patch.object(
            pool, "try_list_devices", return_value=[DeviceStatus(serial="wanted", state="device")]
        ):
            assert pool.validate_explicit_serial("wanted") is None


@pytest.mark.asyncio
async def test_submission_probe_never_checks_another_device(monkeypatch):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    probe = AdbDeviceProbe(target_serial="foreign")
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
    assert result.metadata["active_device"]["serial"] == "wanted"
    assert result.summary == "Device Locked"
    assert [call.args[1] for call in lock.call_args_list] == ["wanted"]
    with pytest.raises(ValueError, match="not connected"):
        await probe.probe_submission_readiness("absent")
    with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL"):
        await probe.probe_submission_readiness()


@pytest.fixture
def fake_background(monkeypatch):
    fake_agent = MagicMock()
    fake_agent._device_context = SimpleNamespace(device_id="wanted")
    fake_agent.run_task = AsyncMock(return_value="done")
    fake_agent.clean = AsyncMock()
    monkeypatch.setattr(background.device_utils, "resolve_adb_path", lambda: "adb")
    monkeypatch.setattr(background.device_utils, "get_connected_devices", lambda _: ["wanted"])
    monkeypatch.setattr(device_pool, "select_device", lambda: "foreign")
    monkeypatch.setattr(background, "resolve_profile_file", lambda: None)
    monkeypatch.setattr(background, "_initialize_agent", AsyncMock())
    monkeypatch.setattr(background, "notify", MagicMock())
    with (
        patch("artemis.sdk.builders.Builders", MagicMock()) as builders,
        patch("artemis.sdk.Agent", return_value=fake_agent),
        patch("artemis.sdk.types.AgentProfile", MagicMock()),
        patch("artemis.config.initialize_llm_config", return_value=MagicMock()),
    ):
        yield fake_agent, builders


@pytest.mark.asyncio
@pytest.mark.parametrize("serial", MISSING)
async def test_background_rejects_missing_serial_before_trace_or_device(
    monkeypatch, fake_background, serial
):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with patch.object(trace_store, "get_trace_dir", wraps=trace_store.get_trace_dir) as directory:
        with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL"):
            await background.run_task("missing", "Goal", "Pro", "", device_serial=serial)
    directory.assert_not_called()
    fake_background[0].run_task.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["absent", "rebound"])
async def test_background_errors_instead_of_running_on_other_serial(
    monkeypatch, fake_background, failure
):
    agent, builders = fake_background
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    if failure == "absent":
        monkeypatch.setattr(background.device_utils, "get_connected_devices", lambda _: ["foreign"])
    else:
        agent._device_context.device_id = "foreign"
    trace_store.init_trace(
        trace_id="strict", task_desc="Goal", model="Pro", conversation_id="", device_serial="wanted"
    )
    with patch.object(
        trace_store, "update_trace_device_serial", wraps=trace_store.update_trace_device_serial
    ) as update:
        await background.run_task("strict", "Goal", "Pro", "", device_serial="wanted")
    assert trace_store.read_status("strict")["status"] == "failed"
    agent.run_task.assert_not_called()
    assert all(call.args[1] == "wanted" for call in update.call_args_list)
    if failure == "rebound":
        builders.AgentConfig.with_default_profile.return_value.for_device.assert_called_once()


@pytest.mark.asyncio
async def test_strict_http_keeps_explicit_target(monkeypatch):
    # Start with missing serial: this test must also detect the pre-fix bug.
    await test_http_rejects_missing_serial_before_probe_or_queue(monkeypatch, None)
    with (
        patch.object(device_pool, "validate_explicit_serial_async", return_value=None),
        patch.object(
            tasks.readiness_engine, "run_device_submission_probe", return_value=None
        ) as probe,
        patch.object(
            tasks.task_queue_service, "enqueue_tasks", return_value={"ok": True}
        ) as enqueue,
    ):
        await tasks.run_task(RunRequest(goal="Goal", device_serial="wanted"))
    probe.assert_awaited_once_with(target_serial="wanted")
    assert enqueue.call_args.kwargs["device_serial"] == "wanted"


@pytest.mark.asyncio
@pytest.mark.parametrize("environment", REMOTE)
async def test_remote_heal_and_restart_never_control_server(monkeypatch, tmp_path, environment):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    private, public = tmp_path / "adbkey", tmp_path / "adbkey.pub"
    private.write_bytes(b"")
    public.write_bytes(b"")
    monkeypatch.setattr(adb_keys, "get_adb_key_paths", lambda: (private, public))
    with patch("subprocess.run") as run:
        healed = adb_keys.heal_adb_keys(adb_path="adb")
        restarted = await ReadinessEngine().restart_adb_server()
    run.assert_not_called()
    assert healed["skipped"] and not healed["repaired"]
    assert restarted["skipped"]
    assert private.read_bytes() == b"" and public.read_bytes() == b""
    assert "remote" in healed["message"].lower()
    # The same entry points retain lifecycle commands for the local default.
    for name in environment:
        monkeypatch.setenv(name, LOCAL_ENV[name])
    private.write_bytes(b"")
    with patch("subprocess.run") as run:
        run.return_value.returncode = 0
        adb_keys.heal_adb_keys(adb_path="adb")
        await ReadinessEngine().restart_adb_server()
    commands = [call.args[0][1] for call in run.call_args_list]
    assert commands.count("kill-server") == 2
    assert commands.count("start-server") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("environment", REMOTE)
async def test_remote_pool_does_not_start_server(monkeypatch, environment):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    pool = DevicePool()
    with (
        patch.object(pool, "_resolve_adb", return_value="adb"),
        patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as spawn,
    ):
        await pool._start_adb_server(0.1)
    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_diagnose_skips_device_work_without_explicit_serial(monkeypatch):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    adb = ProbeResult(
        id="android_adb",
        category=ProbeCategory.DEVICE,
        title="ADB",
        summary="Connected",
        description="Ready",
        status=ProbeStatus.PASS,
        metadata={"installed": True, "devices": [{"serial": "foreign", "state": "device"}]},
    )
    with (
        patch.object(diagnose, "_device_smoke_test", new_callable=AsyncMock) as smoke,
        patch.object(diagnose, "_helper_status") as status,
        patch.object(diagnose.helper_manager, "provision") as provision,
        patch.object(diagnose, "_hierarchy_backend", return_value="helper"),
    ):
        result = await diagnose._run_device_probe(adb, None)
        fix = diagnose._helper_fix(adb, None)
        assert diagnose._helper_target(adb, None) is None
    assert result["skipped"] and "ARTEMIS_REQUIRE_SERIAL" in result["error"]
    assert fix["skipped"] and "ARTEMIS_REQUIRE_SERIAL" in fix["message"]
    smoke.assert_not_called()
    status.assert_not_called()
    provision.assert_not_called()


@pytest.mark.asyncio
async def test_full_probe_skips_all_device_enrichment_without_call_target(monkeypatch):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    probe = AdbDeviceProbe(target_serial="foreign")
    proc = MagicMock(returncode=0)
    proc.communicate = AsyncMock(
        return_value=(b"List of devices attached\nforeign device\nwanted device\n", b"")
    )
    lock, shell = AsyncMock(return_value=False), AsyncMock(return_value="")
    monkeypatch.setattr(probe, "_get_dashboard_lock_state", lock)
    monkeypatch.setattr(probe, "_run_adb_shell", shell)
    with patch("asyncio.create_subprocess_exec", return_value=proc):
        devices = await probe._parse_adb_devices("adb")
    assert len(devices) == 2
    lock.assert_not_called()
    shell.assert_not_called()


@pytest.mark.asyncio
async def test_console_stream_cannot_pick_foreign_device(monkeypatch):
    from apps.admin_console.routers import stream
    from apps.admin_console.services.device_stream_service import DeviceStreamService

    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as spawn:
        with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL"):
            await DeviceStreamService().get_device_serial()
        with pytest.raises(HTTPException, match="ARTEMIS_REQUIRE_SERIAL"):
            await stream.stream_device_live()
        with pytest.raises(HTTPException, match="ARTEMIS_REQUIRE_SERIAL"):
            await stream.get_device_stream_state()
    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_remote_recovery_advice_omits_kill_server(monkeypatch):
    monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    monkeypatch.setattr(diagnose, "_collect_logs", lambda _: {})
    monkeypatch.setattr(diagnose, "_task_state", lambda: {})
    monkeypatch.setattr(diagnose, "_emulator_status", lambda: {})
    assert not re.search(
        r"kill-server|start-server|restart|auto[- ]?heal", str(diagnose._timeout_response([])), re.I
    )
    result = ReadinessEngine._crashed_probe_result(AdbDeviceProbe(), TimeoutError())
    assert not re.search(
        r"kill-server|start-server|restart|auto[- ]?heal", str(result.actions), re.I
    )
    from artemis.core.diagnostics.device_smoke import fix_for_error

    assert not re.search(
        r"kill-server|start-server|restart|auto[- ]?heal",
        str(fix_for_error("offline", "wanted")),
        re.I,
    )


@pytest.mark.asyncio
async def test_mcp_strict_binding_through_daemon_and_standalone(monkeypatch):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with (
        patch.object(
            task_runner, "ensure_daemon_running", return_value=(True, "http://unused")
        ) as daemon,
        patch.object(
            task_runner, "submit_task_to_daemon", return_value={"tasks": [{"session_id": "bound"}]}
        ) as submit,
        patch.object(task_runner.DeviceExecutionLock, "reserve", return_value="ticket") as reserve,
        patch.object(task_runner.DeviceExecutionLock, "transfer_reservation"),
        patch.object(task_runner.subprocess, "Popen", return_value=MagicMock(pid=123)) as spawn,
        patch.object(task_runner, "_start_spawn_watchdog"),
        patch.object(task_runner, "read_ipc_port", return_value=None) as ipc,
        patch("artemis.runtime.daemon_client.is_daemon_running") as probe,
        patch.object(
            device_pool,
            "try_list_devices",
            return_value=[DeviceStatus(serial="wanted", state="device")],
        ),
    ):
        with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL"):
            task_runner.mobile_run_task("Goal")
        daemon.assert_not_called()
        task_runner.mobile_run_task("Goal", device_serial="wanted")
        assert submit.call_args.kwargs["device_serial"] == "wanted"
        reserve.assert_not_called()
        monkeypatch.setenv("ARTEMIS_STANDALONE", "1")
        task_runner.mobile_run_task("Goal", device_serial="wanted")
        assert reserve.call_args.kwargs["device_id"] == "wanted"
        command = spawn.call_args.args[0]
        assert command[command.index("--device-serial") + 1] == "wanted"
        assert spawn.call_args.kwargs["env"]["ADB_DEVICE_SERIAL"] == "wanted"

    ipc.assert_called_once()
    probe.assert_not_called()


@pytest.mark.asyncio
async def test_mobile_diagnose_scopes_target_and_skips_untargeted_checks(monkeypatch):
    from artemis.core.diagnostics.schema import SystemReadinessReport

    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    probe = AdbDeviceProbe(target_serial="foreign")
    monkeypatch.setattr(probe, "_locate_adb", lambda: "adb")
    monkeypatch.setattr(probe, "_locate_emulator", lambda: None)
    monkeypatch.setattr(probe, "_list_installed_avds", lambda _: [])
    monkeypatch.setattr(probe, "_get_adb_version", AsyncMock(return_value="adb"))
    monkeypatch.setattr(
        probe,
        "_parse_adb_devices",
        AsyncMock(
            return_value=[
                DeviceInfo(serial="foreign", is_locked=False),
                DeviceInfo(serial="wanted", is_locked=True),
            ]
        ),
    )
    host = ProbeResult(
        id="integration_host",
        category=ProbeCategory.RUNTIME,
        title="Host",
        summary="Ready",
        description="Ready",
        status=ProbeStatus.PASS,
    )

    async def collect():
        result = await probe.probe()
        active = result.metadata.get("active_device")
        report = SystemReadinessReport(
            overall_ready=False,
            blocker_count=1,
            passed_blocker_count=0,
            probes=[result],
            active_device=DeviceInfo(**active) if active else None,
            timestamp=0,
        )
        return report, host

    monkeypatch.setattr(diagnose, "collect_readiness", collect)
    monkeypatch.setattr(diagnose, "_collect_logs", lambda _: {})
    monkeypatch.setattr(diagnose, "_task_state", lambda: {})
    monkeypatch.setattr(diagnose, "_emulator_status", lambda: {})
    monkeypatch.setattr(diagnose, "_helper_status", lambda serial: {"serial": serial})
    with patch.object(diagnose, "_apply_safe_fixes", return_value=[]) as fixes:
        result = await diagnose.mobile_diagnose(probe_device=True, attempt_fix=True)
    assert result["device"] is None
    assert result["device_probe"]["skipped"]
    assert "ARTEMIS_REQUIRE_SERIAL" in str(result["checks"])
    assert fixes.call_args.args[1] is None
    targeted = await diagnose.mobile_diagnose(device_serial="wanted")
    assert targeted["device"]["serial"] == "wanted"
    # The per-call context must be reset, even though the UI preference is foreign.
    result = await probe.probe()
    assert result.metadata["skipped"]


@pytest.mark.asyncio
async def test_sdk_missing_serial_cannot_reach_first_device_picker(monkeypatch):
    from third_party.mobile_use.sdk.agent import AgentBase

    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    agent = AgentBase()
    agent._config = SimpleNamespace(device_id=None, device_platform=None)
    with (
        patch("third_party.mobile_use.sdk.agent.which", return_value="adb"),
        patch(
            "third_party.mobile_use.sdk.agent.get_first_device",
            side_effect=AssertionError("implicit picker"),
        ) as picker,
    ):
        with pytest.raises(ValueError, match="ARTEMIS_REQUIRE_SERIAL"):
            await agent.init()
    picker.assert_not_called()


def test_awake_policy_ignores_shared_env_and_uses_only_claimed_devices(monkeypatch):
    module = importlib.import_module("artemis.runtime.awake_service")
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
        assert module._discover_connected_device_ids() == ["wanted"]


@pytest.mark.asyncio
async def test_emulator_lifecycle_skips_implicit_discovery(monkeypatch):
    from artemis.core.diagnostics.emulator_manager import emulator_manager

    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with (
        patch.object(emulator_manager, "launch", new_callable=AsyncMock) as launch,
        patch.object(emulator_manager, "stop", new_callable=AsyncMock) as stop,
    ):
        engine = ReadinessEngine()
        for result in (await engine.launch_emulator("My_AVD"), await engine.stop_emulator()):
            assert result["skipped"] and "ARTEMIS_REQUIRE_SERIAL" in result["error"]
    launch.assert_not_called()
    stop.assert_not_called()


def test_cli_forwards_env_serial_as_explicit_daemon_request(monkeypatch):
    from artemis.interfaces.cli.commands import run as cli

    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with (
        patch.object(cli, "ensure_video_recording_available"),
        patch(
            "artemis.runtime.ensure_daemon_running", return_value=(True, "http://unused")
        ) as daemon,
        patch("artemis.runtime.submit_task_to_daemon", return_value={"tasks": [{}]}) as submit,
        patch("artemis.runtime.wait_for_daemon_task", return_value={"status": "completed"}),
        patch.object(cli, "display_local_device_status"),
    ):
        with pytest.raises(SystemExit) as failure:
            cli.run_command("Goal")
        assert failure.value.code == 1
        daemon.assert_not_called()
        monkeypatch.setenv("ADB_DEVICE_SERIAL", "wanted")
        cli.run_command("Goal")
    assert submit.call_args.kwargs["device_serial"] == "wanted"


@pytest.mark.asyncio
async def test_device_validation_exceptions_reject_strict_admission(monkeypatch):
    enqueue_method = TaskQueueService.enqueue_tasks
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with (
        patch.object(
            device_pool, "validate_explicit_serial", side_effect=RuntimeError("ADB unavailable")
        ),
        patch.object(device_pool, "validate_explicit_serial_async", side_effect=RuntimeError()),
        patch.object(TaskQueueService, "ensure_worker_running") as worker,
        patch.object(TaskQueueService, "_find_duplicate_submission", return_value=None),
        patch.object(
            TaskQueueService, "_create_queue_item", return_value={"session_id": "s"}
        ) as create,
        patch.object(TaskQueueService, "_broadcast_startup_progress"),
        patch.object(tasks.task_queue_service, "enqueue_tasks", new_callable=AsyncMock) as enqueue,
        patch.object(
            tasks.readiness_engine, "run_device_submission_probe", return_value=None
        ) as probe,
    ):
        rejection = task_runner._validate_device_serial("wanted")
        assert rejection is not None and rejection["status"] == "failed"
        result = await tasks.run_task(RunRequest(goal="Goal", device_serial="wanted"))
        assert result["status"] == "rejected"
        result = await enqueue_method(["Goal"], device_serial="wanted")
        assert result["status"] == "rejected"
    create.assert_not_called()
    enqueue.assert_not_called()
    probe.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("corrupted", [False, True])
async def test_remote_unauthorized_probe_never_suggests_server_restart(
    monkeypatch, tmp_path, corrupted
):
    monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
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
    result = await probe.probe()
    assert not re.search(
        r"kill-server|start-server|restart|auto[- ]?heal", str(result.actions), re.I
    )
    assert "start-server" not in str(result.actions)


@pytest.mark.parametrize("environment", REMOTE)
def test_endpoint_settings_priority_and_lifecycle_policy(monkeypatch, environment):
    from artemis.runtime.adb_endpoint import (
        current_adb_endpoint,
        local_adb_server_control_allowed,
    )

    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    # The original snapshot ignores Android aliases/socket and prioritizes settings.
    endpoint = current_adb_endpoint()
    assert (endpoint.host, endpoint.port) == ("127.0.0.1", 5037)
    assert endpoint.is_local_default
    # Lifecycle protection independently honors every raw remote alias/socket.
    assert not local_adb_server_control_allowed()


@pytest.mark.parametrize("flag", [None, "1"])
@pytest.mark.parametrize("configured_port", [5037, 5040])
def test_android_port_does_not_override_settings_port(monkeypatch, flag, configured_port):
    from artemis.runtime.adb_endpoint import current_adb_endpoint

    if flag is not None:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", flag)
    monkeypatch.setattr(settings, "ADB_PORT", configured_port)
    monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    assert current_adb_endpoint().port == configured_port


def test_endpoint_callers_preserve_legacy_precedence(monkeypatch):
    from artemis.core.diagnostics.adb_server_connection import AdbServerConnectionManager
    from artemis.runtime.adb_endpoint import adb_command, local_adb_server_control_allowed

    monkeypatch.setattr(settings, "ADB_HOST", "configured.example")
    monkeypatch.setattr(settings, "ADB_PORT", 5040)
    monkeypatch.setenv("ADB_HOST", "environment.example")
    monkeypatch.setenv("ADB_PORT", "15038")
    monkeypatch.setenv("ANDROID_ADB_SERVER_HOST", "android.example")
    monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    monkeypatch.setenv("ADB_SERVER_SOCKET", "localfilesystem:/tmp/shared-adb")
    monkeypatch.setenv("ARTEMIS_ADB_ENDPOINT_ID", "original")
    manager = AdbServerConnectionManager(env_files=[])
    snapshot = manager.status()["endpoint"]
    assert (snapshot["host"], snapshot["port"]) == ("configured.example", 5040)
    with patch("artemis.runtime.adb_endpoint.toolchain.resolve", return_value="adb"):
        assert adb_command(["devices"]) == [
            "adb",
            "-H",
            "configured.example",
            "-P",
            "5040",
            "devices",
        ]
    target = TaskQueueService._task_target({"device_serial": "wanted"})
    assert (target.endpoint.host, target.endpoint.port) == ("configured.example", 5040)
    assert target.serial == "wanted"
    synchronized = manager.synchronize_environment()
    assert (synchronized.host, synchronized.port) == ("configured.example", 5040)
    assert not local_adb_server_control_allowed()


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [None, "0", "false"])
async def test_http_submission_value_error_is_unchanged_without_flag(monkeypatch, flag):
    if flag is not None:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", flag)
    failure = ValueError("original readiness failure")
    with (
        patch.object(tasks.readiness_engine, "run_device_submission_probe", side_effect=failure),
        patch.object(tasks.task_queue_service, "enqueue_tasks", new_callable=AsyncMock) as enqueue,
    ):
        with pytest.raises(ValueError) as error:
            await tasks.run_task(RunRequest(goal="Goal"))
    assert error.value is failure
    enqueue.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [None, "0", "false"])
async def test_http_does_not_mutate_request_without_flag(monkeypatch, flag):
    if flag is not None:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", flag)
    request = RunRequest(goal="Goal")
    original_fields = request.model_fields_set.copy()
    with (
        patch.object(tasks.readiness_engine, "run_device_submission_probe", return_value=None),
        patch.object(tasks.task_queue_service, "enqueue_tasks", return_value={"status": "queued"}),
    ):
        result = await tasks.run_task(request)
    assert result["status"] == "queued"
    assert request.model_fields_set == original_fields


@pytest.mark.parametrize("flag", [None, "0", "false"])
def test_diagnostic_context_is_untouched_without_flag(monkeypatch, flag):
    from artemis.runtime.serial_policy import diagnostic_serial, diagnostic_target

    if flag is not None:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", flag)
    token = diagnostic_serial.set("outer")
    try:
        with diagnostic_target("inner"):
            assert diagnostic_serial.get() == "outer"
    finally:
        diagnostic_serial.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", [None, "0", "false"])
async def test_sdk_checks_adb_before_reading_device_config_without_flag(monkeypatch, flag):
    from third_party.mobile_use.sdk.agent import AgentBase, ExecutableNotFoundError

    if flag is not None:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", flag)
    agent = AgentBase()
    with patch("third_party.mobile_use.sdk.agent.which", return_value=None):
        with pytest.raises(ExecutableNotFoundError):
            await agent.init()


@pytest.mark.asyncio
async def test_restart_preserves_invalid_endpoint_error(monkeypatch):
    from artemis.core.diagnostics.adb_server_connection import adb_server_connection

    failure = ValueError("invalid configured endpoint")
    with (
        patch.object(adb_server_connection, "current_endpoint", side_effect=failure),
        patch("subprocess.run") as run,
    ):
        with pytest.raises(ValueError) as error:
            await ReadinessEngine().restart_adb_server()
    assert error.value is failure
    run.assert_not_called()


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
        isolated.__wrapped__(scoped, tmp_path)
        AdbServerConnectionManager._activate(AdbEndpoint.create("127.0.0.1", 15037))
    assert {name: os.environ.get(name) for name in keys} == before
    if initially_absent:
        assert key not in os.environ
