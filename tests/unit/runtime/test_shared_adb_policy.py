"""Shared-ADB policy and guidance regressions; external/device interactions are mocked."""

import asyncio
import socket
import urllib.request
import importlib
import json
import os
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import typer
from fastapi import HTTPException

from artemis.config import settings
from artemis.core.diagnostics import adb_keys
from artemis.core.diagnostics.engine import ReadinessEngine
from artemis.core.diagnostics.probes.adb_probe import AdbDeviceProbe
from artemis.core.diagnostics.schema import DeviceInfo, ProbeCategory, ProbeResult, ProbeStatus
from artemis.runtime import device_pool, trace_store
from artemis.runtime.adb_endpoint import AdbEndpoint
from artemis.runtime.device_lock import DeviceExecutionLock
from artemis.runtime.serial_policy import REQUIRE_SERIAL_MESSAGE
from apps.admin_console.routers import tasks
from apps.admin_console.schemas.task_schema import RunRequest
from apps.admin_console.services.task_queue_service import TaskQueueService
from mcp_server.tools import diagnose, task_runner

LOCAL_ENV = {
    "ADB_SERVER_SOCKET": "tcp:127.0.0.1:5037",
    "ADB_HOST": "127.0.0.1",
    "ADB_PORT": "5037",
    "ANDROID_ADB_SERVER_HOST": "127.0.0.1",
    "ANDROID_ADB_SERVER_ADDRESS": "127.0.0.1",
    "ANDROID_ADB_SERVER_PORT": "5037",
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
    for key in [
        "ARTEMIS_REQUIRE_SERIAL",
        "ARTEMIS_STANDALONE",
        "ARTEMIS_TASK_WORKER",
        "ARTEMIS_DEVICE_QUEUE_TICKET",
        "ARTEMIS_DEVICE_ID",
        "ADB_DEVICE_SERIAL",
        "ARTEMIS_CLOUD_MODE",
        "ARTEMIS_ADB_ENDPOINT_ID",
    ]:
        monkeypatch.setenv(key, os.environ.get(key, ""))
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(settings, "ADB_HOST", "127.0.0.1")
    monkeypatch.setattr(settings, "ADB_PORT", 5037)
    monkeypatch.setattr(settings, "ADB_DEVICE_SERIAL", None)
    monkeypatch.setattr(trace_store, "TRACES_DIR", str(tmp_path / "traces"))
    monkeypatch.setattr("artemis.runtime.device_lock.get_temp_dir", lambda *_: tmp_path)


def probe(summary="Ready", devices=None, corrupted=False):
    return ProbeResult(
        id="android_adb",
        category=ProbeCategory.DEVICE,
        title="ADB",
        summary=summary,
        description="ADB",
        status=ProbeStatus.WARN,
        metadata={
            "installed": True,
            "devices": devices or [],
            "adb_keys": {"is_corrupted": corrupted},
            "installed_avds": ["AVD"],
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        None,
        "",
        "  ",
        "pending",
        "any",
        "default-device",
        "probe",
        "locked",
        "unknown",
        "validation",
        "validation_error",
    ],
)
async def test_policy_rejection_has_machine_reason(monkeypatch, case):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    serial = (
        "wanted"
        if case in ["probe", "locked", "unknown", "validation", "validation_error"]
        else case
    )
    result = probe(
        "Device Locked"
        if case == "locked"
        else "Lock State Unknown"
        if case == "unknown"
        else "Ready"
    )
    with (
        patch.object(
            device_pool,
            "validate_explicit_serial_async",
            return_value="device absent" if case == "validation" else None,
            side_effect=RuntimeError() if case == "validation_error" else None,
        ),
        patch.object(
            tasks.readiness_engine,
            "run_device_submission_probe",
            side_effect=ValueError("device disappeared") if case == "probe" else None,
            return_value=result,
        ),
        patch.object(tasks.task_queue_service, "enqueue_tasks", new_callable=AsyncMock) as enqueue,
    ):
        response = await tasks.run_task(RunRequest(goal="Goal", device_serial=serial))
    assert response["status"] == "rejected" and response["reason"] == "serial_required"
    assert response["error"] and response["tasks"] == []
    enqueue.assert_not_called()


@pytest.mark.asyncio
async def test_queue_policy_rejection_reason_and_legacy_control(monkeypatch):
    with patch.object(device_pool, "validate_explicit_serial_async", return_value="device absent"):
        legacy = await TaskQueueService._reject_unavailable_device("wanted")
        assert legacy["status"] == "rejected" and "reason" not in legacy
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
        strict = await TaskQueueService._reject_unavailable_device("wanted")
        assert strict["reason"] == "serial_required"
    with patch.object(TaskQueueService, "ensure_worker_running") as worker:
        result = await TaskQueueService.enqueue_tasks(["Goal"])
    assert result["reason"] == "serial_required"
    worker.assert_not_called()


@pytest.mark.parametrize("client", ["run", "batch"])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("reason", [None, "other_rejection", "serial_required"])
def test_cli_only_policy_reason_blocks_fallback(monkeypatch, client, strict, reason):
    module = importlib.import_module(f"artemis.interfaces.cli.commands.{client}")
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    response = {"status": "rejected", "error": "denied"}
    if reason is not None:
        response["reason"] = reason
    submit = "submit_task_to_daemon" if client == "run" else "submit_batch_to_daemon"
    execute = "execute_task" if client == "run" else "run_batch_tasks"
    with (
        patch("artemis.runtime.ensure_daemon_running", return_value=(True, "http://unused")),
        patch(f"artemis.runtime.{submit}", return_value=response),
        patch.object(module, execute, new_callable=AsyncMock) as local,
    ):
        if client == "run":
            monkeypatch.setattr(module, "ensure_video_recording_available", lambda *_: None)
            monkeypatch.setattr(module, "display_local_device_status", lambda *a, **k: None)

            def call():
                return module.run_command("Goal", device_serial="wanted")
        else:

            def call():
                return module.batch_command(goals=["Goal"])

        if reason == "serial_required":
            with pytest.raises(SystemExit) as failure:
                call()
            assert failure.value.code == 1
            local.assert_not_called()
        else:
            call()
            local.assert_awaited_once()


@pytest.mark.parametrize("reason", [None, "other_rejection", "serial_required"])
def test_mcp_preserves_daemon_reason_in_failed_trace(monkeypatch, reason):
    response = {"status": "rejected", "error": "denied"}
    if reason is not None:
        response["reason"] = reason
    with (
        patch.object(task_runner, "ensure_daemon_running", return_value=(True, "http://unused")),
        patch.object(task_runner, "submit_task_to_daemon", return_value=response),
        patch.object(task_runner, "_validate_device_serial", return_value=None),
        patch.object(task_runner.subprocess, "Popen") as spawn,
    ):
        result = task_runner.mobile_run_task("Goal", device_serial="wanted")
    status = trace_store.read_status(result["trace_id"])
    assert result["status"] == status["status"] == "failed"
    assert result["error"] == status["error"] == "denied"
    if reason is not None:
        assert result["reason"] == status["reason"] == reason
    else:
        assert "reason" not in result and "reason" not in status
    spawn.assert_not_called()


@pytest.mark.parametrize("serial", [None, "", "pending", "any", "default-device"])
def test_helper_requires_call_serial_but_preserves_legacy(monkeypatch, capsys, serial):
    from artemis.interfaces.cli.commands import helper

    with patch.object(
        helper.device_pool, "get_ready_devices", return_value=[SimpleNamespace(serial="foreign")]
    ) as devices:
        assert helper._resolve_serial(serial) == (serial or "foreign")
        devices.reset_mock()
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
        with pytest.raises(typer.Exit) as error:
            helper._resolve_serial(serial)
        assert error.value.exit_code == 1
        assert REQUIRE_SERIAL_MESSAGE in capsys.readouterr().out
        devices.assert_not_called()
        assert helper._resolve_serial("wanted") == "wanted"


@pytest.mark.parametrize(
    "entry", ["install", "status", "uninstall", "parity", "all", "all_explicit"]
)
def test_helper_entrypoints_cannot_implicitly_act(monkeypatch, entry, capsys):
    from artemis.interfaces.cli.commands import helper

    with (
        patch.object(
            helper.device_pool,
            "get_ready_devices",
            return_value=[SimpleNamespace(serial="foreign", is_busy=False)],
        ) as devices,
        patch.object(helper, "_install_one", return_value=True) as install,
        patch.object(helper.helper_manager, "status", return_value={}) as status,
        patch.object(helper.helper_manager, "uninstall", return_value=True) as uninstall,
        patch(
            "artemis.core.diagnostics.hierarchy_parity.compare_backends", return_value={"ok": True}
        ) as parity,
    ):

        def call(serial=None):
            if entry in ["all", "all_explicit", "install"]:
                helper.helper_install(
                    serial="wanted" if entry == "all_explicit" else serial,
                    all_devices=entry in ["all", "all_explicit"],
                )
            elif entry == "status":
                helper.helper_status(serial=serial, as_json=True)
            elif entry == "uninstall":
                helper.helper_uninstall(serial=serial, yes=True)
            else:
                with pytest.raises(typer.Exit) as success:
                    helper.helper_parity(serial=serial, as_json=True)
                assert success.value.exit_code == 0

        action = (
            install
            if entry in ["all", "all_explicit", "install"]
            else status
            if entry == "status"
            else uninstall
            if entry == "uninstall"
            else parity
        )
        # Legacy selection still reaches the sole ready device, including --all.
        call()
        assert action.call_args.args[0] == "foreign"
        for mock in [devices, install, status, uninstall, parity]:
            mock.reset_mock()
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
        with pytest.raises(typer.Exit) as error:
            # Invoke parity directly: its successful JSON exit is not expected here.
            if entry == "parity":
                helper.helper_parity(as_json=True)
            else:
                call()
        assert error.value.exit_code == 1
        assert REQUIRE_SERIAL_MESSAGE in capsys.readouterr().out
        for mock in [devices, install, status, uninstall, parity]:
            mock.assert_not_called()
        if entry not in ["all", "all_explicit"]:
            call("wanted")
            assert action.call_args.args[0] == "wanted"
            devices.assert_not_called()


@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("kind", ["active", "queued"])
@pytest.mark.parametrize("scope", ["self", "other", None])
@pytest.mark.parametrize("strict", [False, True])
def test_awake_claims_are_scoped_to_connected_endpoint(monkeypatch, kind, scope, strict, remote):
    module = importlib.import_module("artemis.runtime.awake_service")
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    if remote:
        for name in ["ADB_PORT", "ANDROID_ADB_SERVER_PORT"]:
            monkeypatch.setenv(name, "15037")
        monkeypatch.setenv("ADB_SERVER_SOCKET", "tcp:127.0.0.1:15037")
        monkeypatch.setattr(settings, "ADB_PORT", 15037)
    own = AdbEndpoint.create("127.0.0.1", 15037 if remote else 5037).identity
    other = AdbEndpoint.create("127.0.0.1", 5037 if remote else 15037).identity
    lock_scope = own if scope == "self" else other if scope == "other" else None
    owner = SimpleNamespace(device_id="emulator-5554", lock_scope=lock_scope)
    queued = {"device_serial": "emulator-5554", "adb_endpoint_id": lock_scope}
    monkeypatch.setattr(module, "_awake_enabled", lambda: True)
    client = MagicMock()
    client.device_list.return_value = [SimpleNamespace(serial="emulator-5554")]
    with (
        patch.object(module, "AdbClient", return_value=client) as factory,
        patch.object(
            DeviceExecutionLock,
            "get_active_owners",
            return_value={"owner": owner} if kind == "active" else {},
        ),
        patch.object(
            DeviceExecutionLock,
            "get_queued_tasks",
            return_value=[queued] if kind == "queued" else [],
        ),
    ):
        result = module._discover_connected_device_ids()
    assert result == (["emulator-5554"] if not strict or scope == "self" else [])
    factory.assert_called_once_with(host="127.0.0.1", port=15037 if remote else 5037)


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("key_state", ["corrupt", "healthy", "missing"])
def test_remote_key_repair_is_noop(monkeypatch, tmp_path, force, key_state):
    monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    private, public = tmp_path / "adbkey", tmp_path / "adbkey.pub"
    if key_state != "missing":
        private.write_bytes(
            b"corrupt private"
            if key_state == "corrupt"
            else b"-----BEGIN PRIVATE KEY-----" + b"x" * 200
        )
        public.write_bytes(b"public")
    before = [
        (p.read_bytes(), p.stat().st_mtime_ns) if p.exists() else None for p in [private, public]
    ]
    monkeypatch.setattr(adb_keys, "get_adb_key_paths", lambda: (private, public))
    with patch("subprocess.run") as run:
        result = adb_keys.heal_adb_keys(adb_path="adb", force=force)
    assert result["skipped"] and not result["repaired"]
    assert before == [
        (p.read_bytes(), p.stat().st_mtime_ns) if p.exists() else None for p in [private, public]
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == (
        [] if key_state == "missing" else ["adbkey", "adbkey.pub"]
    )
    run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("devices", [[], [DeviceInfo(serial="foreign", state="unauthorized")]])
async def test_remote_advice_has_no_lifecycle_actions(monkeypatch, tmp_path, devices):
    monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    private, public = tmp_path / "key", tmp_path / "key.pub"
    private.write_bytes(b"")
    monkeypatch.setattr(adb_keys, "get_adb_key_paths", lambda: (private, public))
    check = AdbDeviceProbe()
    monkeypatch.setattr(check, "_locate_adb", lambda: "adb")
    monkeypatch.setattr(check, "_locate_emulator", lambda: None)
    monkeypatch.setattr(check, "_list_installed_avds", lambda _: ["AVD"])
    monkeypatch.setattr(check, "_get_adb_version", AsyncMock(return_value="adb"))
    monkeypatch.setattr(check, "_parse_adb_devices", AsyncMock(return_value=devices))
    result = await check.probe()
    from artemis.core.diagnostics.device_smoke import fix_for_error
    from artemis.core.diagnostics.schema import ProbeAction

    for label, payload in [
        ("Restart ADB", "adb kill-server && adb start-server"),
        ("Auto-Heal ADB Keys", "artemis doctor --fix"),
    ]:
        action = ProbeAction(action_type="command", label=label, payload=payload)
        assert diagnose._render_action_lines(action, installed_avds=[]) == []
        with monkeypatch.context() as local:
            local.setenv("ANDROID_ADB_SERVER_PORT", "5037")
            assert diagnose._render_action_lines(action, installed_avds=[])
    for error in ["offline", "uiautomator timeout"]:
        assert not re.search(
            r"kill-server|start-server|restart|auto[- ]?heal",
            str(fix_for_error(error, "wanted")),
            re.I,
        )
        with monkeypatch.context() as local:
            local.setenv("ANDROID_ADB_SERVER_PORT", "5037")
            assert re.search(r"restart|kill-server", str(fix_for_error(error, "wanted")), re.I)
    steps = diagnose._device_steps(
        result,
        attempt_fix=False,
        requested_device=None,
        emulator=None,
        launch_requested=False,
        tasks={"active": [], "queued": []},
    )
    failure = ReadinessEngine._crashed_probe_result(check, TimeoutError())
    monkeypatch.setattr(diagnose, "_collect_logs", lambda _: {})
    monkeypatch.setattr(diagnose, "_task_state", lambda: {})
    monkeypatch.setattr(diagnose, "_emulator_status", lambda: {})
    text = str(
        [
            result.actions,
            result.description,
            steps,
            failure.actions,
            failure.description,
            diagnose._timeout_response([])["next_steps"],
        ]
    )
    assert not re.search(r"kill-server|start-server|restart|auto[- ]?heal", text, re.I), text


@pytest.mark.asyncio
async def test_strict_guidance_is_actionable_without_dead_ends(monkeypatch):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    result = probe(devices=[{"serial": "foreign", "state": "device"}])
    monkeypatch.setattr(diagnose, "_emulator_status", lambda: None)
    _, steps = await diagnose._handle_launch_avd("AVD", result)
    steps += diagnose._device_steps(
        result,
        attempt_fix=False,
        requested_device=None,
        emulator=None,
        launch_requested=False,
        tasks={"active": [], "queued": []},
    )
    text = " ".join(steps)
    assert "device_serial" in text and "owner" in text
    assert "launch_avd=" not in text
    helper = diagnose._helper_steps(
        {"serial": "wanted", "backend": "helper", "installed": False, "bundled_apk_present": True},
        attempt_fix=False,
    )
    assert 'device_serial="wanted"' in " ".join(helper)
    assert "mobile_diagnose(attempt_fix=true)" not in " ".join(helper)


def test_claimed_serials_filter_uses_existing_lock_key(monkeypatch):
    local = AdbEndpoint.local().identity
    remote = AdbEndpoint.create("127.0.0.1", 15037).identity
    owners = {
        "local": SimpleNamespace(device_id="emulator-5554", lock_scope=local),
        "remote": SimpleNamespace(device_id="emulator-5554", lock_scope=remote),
        "other": SimpleNamespace(device_id="other", lock_scope=remote),
        "legacy": SimpleNamespace(device_id="legacy", lock_scope=None),
    }
    queued = [
        {"device_serial": "queued-local", "adb_endpoint_id": local},
        {"device_serial": "queued-remote", "adb_endpoint_id": remote},
        {"device_serial": "pending", "adb_endpoint_id": local},
    ]
    with (
        patch.object(DeviceExecutionLock, "get_active_owners", return_value=owners),
        patch.object(DeviceExecutionLock, "get_queued_tasks", return_value=queued),
    ):
        assert device_pool.get_claimed_serials() == {
            "emulator-5554",
            "other",
            "legacy",
            "queued-local",
            "queued-remote",
        }
        assert device_pool.get_claimed_serials(lock_scope=local) == {
            "emulator-5554",
            "queued-local",
        }
        assert device_pool.get_claimed_serials(lock_scope=remote) == {
            "emulator-5554",
            "other",
            "queued-remote",
        }


def test_awake_connection_and_claim_scope_share_one_snapshot(monkeypatch):
    module = importlib.import_module("artemis.runtime.awake_service")
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    monkeypatch.setenv("ADB_PORT", "15037")
    # The canonical resolver retains settings precedence; both consumers must agree.
    client = MagicMock()
    client.device_list.return_value = [SimpleNamespace(serial="emulator-5554")]
    with (
        patch.object(module, "_awake_enabled", return_value=True),
        patch.object(module, "AdbClient", return_value=client) as factory,
        patch.object(device_pool, "get_claimed_serials", return_value={"emulator-5554"}) as claims,
    ):
        assert module._discover_connected_device_ids() == ["emulator-5554"]
    factory.assert_called_once_with(host="127.0.0.1", port=5037)
    claims.assert_called_once_with(lock_scope=AdbEndpoint.local().identity)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["absent", "unauthorized", "ready"])
@pytest.mark.parametrize("corrupted", [False, True])
async def test_remote_fixes_and_rendered_next_steps_are_safe(monkeypatch, state, corrupted):
    from artemis.core.diagnostics.schema import SystemReadinessReport

    monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    devices = (
        []
        if state == "absent"
        else [{"serial": "wanted", "state": "device" if state == "ready" else "unauthorized"}]
    )
    result = probe(devices=devices, corrupted=corrupted)
    report = SystemReadinessReport(
        overall_ready=False, blocker_count=1, passed_blocker_count=0, probes=[result], timestamp=0
    )
    monkeypatch.setattr(diagnose, "_cleanup_stale_locks", lambda: None)
    with (
        patch.object(
            diagnose.readiness_engine,
            "heal_adb_keys",
            return_value={"success": True, "message": "Auto-Heal"},
        ) as heal,
        patch.object(
            diagnose.readiness_engine,
            "restart_adb_server",
            return_value={"success": True, "message": "restart ADB"},
        ) as restart,
        patch.object(diagnose, "_helper_fix", return_value=None),
    ):
        fixes = await diagnose._apply_safe_fixes(report, "wanted")
    heal.assert_not_called()
    restart.assert_not_called()
    steps = diagnose._next_steps(
        [result],
        attempt_fix=True,
        fixes_applied=fixes
        + [
            {"fix": name, "success": True, "message": "Auto-Heal restart ADB"}
            for name in ["heal_adb_keys", "restart_adb_server"]
        ],
        requested_device="wanted",
        env_file=None,
        emulator=None,
        launch_steps=[],
        credentials=None,
        tasks={"active": [], "queued": []},
        device_probe=None,
    )
    assert not re.search(r"kill-server|start-server|restart|auto[- ]?heal", str(steps), re.I)


@pytest.mark.asyncio
@pytest.mark.parametrize("remote", [False, True])
async def test_emulator_lock_diagnostic_advice_is_endpoint_safe(monkeypatch, remote):
    from artemis.core.diagnostics.emulator_manager import EmulatorManager

    if remote:
        monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    manager = EmulatorManager()
    manager._log_buffer.append("AVD is locked")
    process = SimpleNamespace(poll=lambda: 1, pid=123)
    monkeypatch.setattr(manager, "_locate_adb", lambda: "adb")
    with patch("asyncio.sleep", new_callable=AsyncMock):
        await manager._track_boot_lifecycle("AVD", process, 0)
    text = manager.get_status().error
    assert bool(re.search(r"restart.*adb", text, re.I)) is not remote


def test_mcp_docs_state_serial_policy():
    from mcp_server.tools.device_state import mobile_get_device_state

    for tool in [task_runner.mobile_run_task, mobile_get_device_state, diagnose.mobile_diagnose]:
        assert "ARTEMIS_REQUIRE_SERIAL" in tool.__doc__
        assert re.search(r"device_serial: Required", tool.__doc__)


@pytest.mark.parametrize("strict", [False, True])
def test_mcp_validation_failure_reason_and_text(monkeypatch, strict):
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with patch.object(device_pool, "validate_explicit_serial", side_effect=RuntimeError()):
        response = task_runner._validate_device_serial("wanted")
    if strict:
        assert response["reason"] == "serial_required"
        assert response["error"] == response["message"] == "Device validation failed: "
    else:
        assert response is None


@pytest.mark.parametrize("strict", [False, True])
def test_device_probe_missing_target_guidance(monkeypatch, strict):
    from artemis.core.diagnostics.device_smoke import fix_for_error

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    text = " ".join(fix_for_error("no device", "wanted"))
    if strict:
        assert "device_serial" in text and "owner" in text
        assert "launch_avd=" not in text
    else:
        assert "mobile_diagnose(launch_avd=" in text


@pytest.fixture
def ui_selection_engine(monkeypatch):
    """Use the real selection handler/engine, replacing only host/device I/O."""
    from artemis.core.diagnostics import readiness
    from apps.admin_console.routers import system

    engine = ReadinessEngine()
    engine._probes = {"android_adb": engine._adb_probe}
    for module in [system, tasks, diagnose, readiness]:
        monkeypatch.setattr(module, "readiness_engine", engine)
    check = engine._adb_probe
    monkeypatch.setattr(check, "_locate_adb", lambda: "adb")
    monkeypatch.setattr(check, "_locate_emulator", lambda: None)
    monkeypatch.setattr(check, "_list_installed_avds", lambda _: [])
    monkeypatch.setattr(check, "_get_adb_version", AsyncMock(return_value="adb"))
    monkeypatch.setattr(
        check,
        "_parse_adb_devices",
        AsyncMock(
            return_value=[
                DeviceInfo(serial=serial, state="device", is_locked=False)
                for serial in ["pool-choice", "ui-selected", "wanted"]
            ]
        ),
    )
    monkeypatch.setattr(
        check,
        "_get_device_states",
        AsyncMock(
            return_value=[(serial, "device") for serial in ["pool-choice", "ui-selected", "wanted"]]
        ),
    )
    monkeypatch.setattr(check, "_get_confirmed_device_lock_state", AsyncMock(return_value=False))
    monkeypatch.setattr(
        "artemis.core.diagnostics.probes.adb_probe.toolchain.resolve", lambda _: "adb"
    )
    monkeypatch.setattr(
        adb_keys,
        "inspect_adb_keys",
        lambda: SimpleNamespace(is_corrupted=False, to_dict=lambda: {"is_corrupted": False}),
    )
    return engine


async def _select_ui_device(engine, strict):
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from apps.admin_console.routers import system

    # Private in-memory ASGI app: no production lifespan, TCP listener or daemon.
    app = FastAPI()
    app.include_router(system.router)
    app.include_router(tasks.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        result = await client.post("/api/system/devices/select", json={"serial": " ui-selected "})
    assert result.status_code == 200
    response = result.json()
    assert response["status"] == "success" and response["selected_serial"] == "ui-selected"
    assert engine._adb_probe._target_serial == "ui-selected"
    if strict:
        assert response["report"]["active_device"] is None
        assert response["report"]["probes"][0]["status"] == ProbeStatus.SKIPPED.value
    else:
        # The selected preference is exercised, rather than mocking the setter away.
        assert response["report"]["active_device"]["serial"] == "ui-selected"
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("entry", ["http", "enqueue", "mcp_daemon", "mcp_standalone"])
async def test_ui_selection_never_authorizes_implicit_tasks(
    monkeypatch, ui_selection_engine, strict, entry
):
    from apps.admin_console.core.state import ServerState
    from apps.admin_console.services import task_queue_service

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    app = await _select_ui_device(ui_selection_engine, strict)
    state = ServerState()
    monkeypatch.setattr(tasks, "state", state)
    monkeypatch.setattr(task_queue_service, "state", state)
    if entry == "mcp_standalone":
        monkeypatch.setenv("ARTEMIS_STANDALONE", "1")
    with (
        patch.object(TaskQueueService, "ensure_worker_running") as worker,
        patch.object(TaskQueueService, "_find_duplicate_submission", return_value=None),
        patch.object(TaskQueueService, "_broadcast_startup_progress"),
        patch.object(device_pool, "validate_explicit_serial_async", return_value=None),
        patch.object(device_pool, "validate_explicit_serial", return_value=None),
        patch.object(device_pool, "select_device_async", return_value="pool-choice") as pick,
        patch.object(DeviceExecutionLock, "reserve", return_value="ticket") as reserve,
        patch.object(DeviceExecutionLock, "transfer_reservation"),
        patch.object(
            task_runner, "ensure_daemon_running", return_value=(True, "http://unused")
        ) as daemon,
        patch.object(
            task_runner,
            "submit_task_to_daemon",
            side_effect=lambda **kw: {"tasks": [{"session_id": kw["session_id"]}]},
        ) as submit,
        patch.object(task_runner.subprocess, "Popen", return_value=MagicMock(pid=123)) as spawn,
        patch.object(task_runner, "_start_spawn_watchdog"),
        patch.object(task_runner, "read_ipc_port", return_value=None),
    ):

        async def call(serial=None):
            if entry == "http":
                from httpx import ASGITransport, AsyncClient

                async with AsyncClient(
                    transport=ASGITransport(app=app), base_url="http://test"
                ) as client:
                    response = await client.post(
                        "/api/run", json={"goal": "Goal", "device_serial": serial}
                    )
                assert response.status_code == 200
                return response.json()
            if entry == "enqueue":
                return await TaskQueueService.enqueue_tasks(["Goal"], device_serial=serial)
            return task_runner.mobile_run_task("Goal", device_serial=serial)

        if strict and entry.startswith("mcp"):
            with pytest.raises(ValueError, match=REQUIRE_SERIAL_MESSAGE):
                await call()
        else:
            response = await call()
            if strict:
                assert response["status"] == "rejected" and response["reason"] == "serial_required"
            elif entry in ["http", "enqueue"]:
                # Legacy HTTP honors probe preference; direct enqueue uses the pool.
                expected = "ui-selected" if entry == "http" else "pool-choice"
                assert response["tasks"][0]["device_serial"] == expected
            elif entry == "mcp_daemon":
                assert submit.call_args.kwargs["device_serial"] is None
            else:
                assert "device_id" not in reserve.call_args.kwargs
                assert "--device-serial" not in spawn.call_args.args[0]
        if strict:
            assert state.queue_items == []
            for mock in [worker, pick, reserve, daemon, submit, spawn]:
                mock.assert_not_called()
            ui_selection_engine._adb_probe._get_device_states.assert_not_called()
        for mock in [worker, pick, reserve, daemon, submit, spawn]:
            mock.reset_mock()
        # A call argument still authorizes a different target after UI selection.
        response = await call("wanted")
        if entry in ["http", "enqueue"]:
            assert response["tasks"][0]["device_serial"] == "wanted"
            assert reserve.call_args.kwargs["device_id"] == "wanted"
            pick.assert_not_called()
        elif entry == "mcp_daemon":
            assert submit.call_args.kwargs["device_serial"] == "wanted"
        else:
            assert reserve.call_args.kwargs["device_id"] == "wanted"
            command = spawn.call_args.args[0]
            assert command[command.index("--device-serial") + 1] == "wanted"
    assert ui_selection_engine._adb_probe._target_serial == "ui-selected"


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("warm_cache", [False, True])
async def test_ui_selection_does_not_supply_observer_serial(
    monkeypatch, ui_selection_engine, strict, warm_cache
):
    from artemis.mcp import adb_server
    from mcp_server.tools import device_state

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    await _select_ui_device(ui_selection_engine, strict)
    monkeypatch.setattr(adb_server, "_CONTROLLERS", {})
    monkeypatch.setattr(adb_server, "_GLOBAL_CONTROLLER", None)
    monkeypatch.setattr(device_state, "is_ocr_configured", lambda: False)
    client = MagicMock()
    client.device_list.return_value = [
        SimpleNamespace(serial=serial) for serial in ["pool-choice", "ui-selected", "wanted"]
    ]

    def controller(ctx):
        return SimpleNamespace(
            ctx=ctx,
            get_screen_data=AsyncMock(return_value=SimpleNamespace(base64="", elements=[])),
        )

    with (
        patch.object(adb_server, "AdbClient", return_value=client) as factory,
        patch.object(adb_server, "create_screen_client") as screen,
        patch.object(adb_server, "UnifiedMobileController", side_effect=controller),
    ):
        screen.return_value.get_screen_data.return_value = SimpleNamespace(width=1080, height=2400)
        if warm_cache:
            cached = adb_server._get_controller("ui-selected")
            factory.reset_mock()
            screen.reset_mock()
        if strict:
            with pytest.raises(ValueError, match=REQUIRE_SERIAL_MESSAGE):
                adb_server._get_controller()
            text = await device_state.mobile_get_device_state("hierarchy")
            assert REQUIRE_SERIAL_MESSAGE in text
            factory.assert_not_called()
            screen.assert_not_called()
            if warm_cache:
                cached.get_screen_data.assert_not_called()
        else:
            active = adb_server._get_controller()
            assert active.ctx.device.device_id == ("ui-selected" if warm_cache else "pool-choice")
            assert await device_state.mobile_get_device_state("hierarchy") == ""
            active.get_screen_data.assert_awaited_once()
        target = adb_server._get_controller("wanted")
        assert target.ctx.device.device_id == "wanted"
        assert await device_state.mobile_get_device_state("hierarchy", device_serial="wanted") == ""
        target.get_screen_data.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("single_device", [False, True])
async def test_ui_selection_cannot_leak_through_diagnostic_target(
    monkeypatch, ui_selection_engine, strict, single_device
):
    from artemis.core.diagnostics import readiness
    from artemis.core.diagnostics.probes.host_probe import IntegrationHostProbe
    from artemis.runtime.serial_policy import diagnostic_serial, diagnostic_target

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    await _select_ui_device(ui_selection_engine, strict)
    if single_device:
        ui_selection_engine._adb_probe._parse_adb_devices.return_value = [
            DeviceInfo(serial="ui-selected", state="device", is_locked=False)
        ]
    host = ProbeResult(
        id="integration_host",
        category=ProbeCategory.RUNTIME,
        title="Host",
        summary="Ready",
        description="Ready",
        status=ProbeStatus.PASS,
    )
    contexts = []

    async def collect():
        contexts.append(diagnostic_serial.get())
        return await readiness.collect_readiness()

    monkeypatch.setattr(diagnose, "collect_readiness", collect)
    monkeypatch.setattr(diagnose, "_collect_logs", lambda _: {})
    monkeypatch.setattr(diagnose, "_task_state", lambda: {"active": [], "queued": []})
    monkeypatch.setattr(diagnose, "_emulator_status", lambda: None)
    with (
        patch.object(IntegrationHostProbe, "probe", return_value=host),
        patch.object(diagnose, "_device_smoke_test", return_value={"ok": True}) as smoke,
        patch.object(
            diagnose, "_helper_status", return_value={"installed": True, "enabled": True}
        ) as helper,
        diagnostic_target("outer"),
    ):

        async def untargeted():
            response = await diagnose.mobile_diagnose(probe_device=True)
            if strict:
                assert response["verdict"] == "blocked" and response["device"] is None
                assert response["device_probe"]["skipped"]
                assert "device_serial" in str(response["next_steps"])
                smoke.assert_not_called()
                helper.assert_not_called()
            else:
                assert response["device"]["serial"] == "ui-selected"
                assert response["device_probe"]["ok"]
                smoke.assert_awaited_once_with("ui-selected" if single_device else None)
                if single_device:
                    helper.assert_called_once_with("ui-selected")
                else:
                    helper.assert_not_called()
            assert diagnostic_serial.get() == ("outer" if strict else None)
            smoke.reset_mock()
            helper.reset_mock()

        await untargeted()
        target = "ui-selected" if single_device else "wanted"
        response = await diagnose.mobile_diagnose(device_serial=target, probe_device=True)
        smoke.assert_awaited_once_with(target)
        helper.assert_called_once_with(target)
        if strict:
            assert response["device"]["serial"] == target
        assert diagnostic_serial.get() == ("outer" if strict else None)
        smoke.reset_mock()
        helper.reset_mock()
        await untargeted()
    assert contexts == ([None, target, None] if strict else [None, None, None])
    assert diagnostic_serial.get() is None
    assert ui_selection_engine._adb_probe._target_serial == "ui-selected"


def _diagnostic_steps(results, *, fixes=None, target=None, emulator=None):
    return diagnose._next_steps(
        results,
        attempt_fix=True,
        fixes_applied=fixes or [],
        requested_device=target,
        env_file=None,
        emulator=emulator,
        launch_steps=[],
        credentials=None,
        tasks={"active": [], "queued": []},
        device_probe=None,
    )


@pytest.mark.parametrize("kind", ["remote", "untargeted_helper", "applied", "failed"])
def test_fix_outcome_guidance_distinguishes_skips(monkeypatch, kind):
    if kind == "remote":
        monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    if kind == "untargeted_helper":
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    skipped = kind in ["remote", "untargeted_helper"]
    fix = {
        "fix": "adb_connection" if kind == "remote" else "accessibility_helper",
        "success": kind in ["remote", "applied"],
        "skipped": skipped,
        "skip_reason": "remote_lifecycle"
        if kind == "remote"
        else "serial_required"
        if skipped
        else None,
        "message": "server owner controls lifecycle"
        if kind == "remote"
        else REQUIRE_SERIAL_MESSAGE
        if skipped
        else "result",
    }
    line = next(s for s in _diagnostic_steps([], fixes=[fix]) if s.startswith("Auto-fix "))
    if skipped:
        assert "not attempted" in line and "Action:" in line and fix["message"] in line
        assert "applied" not in line and "did not help" not in line
        assert ("owner" if kind == "remote" else "device_serial") in line
    else:
        assert ("applied" if kind == "applied" else "did not help") in line
        if kind == "failed":
            # Unflagged local formatting remains the base contract.
            fix["skipped"] = True
            fix["skip_reason"] = "lifecycle_locked"
            legacy = next(
                s for s in _diagnostic_steps([], fixes=[fix]) if s.startswith("Auto-fix ")
            )
            assert "did not help" in legacy


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_remote_local_keys_do_not_suppress_helper_fix(monkeypatch, strict):
    from artemis.core.diagnostics.schema import SystemReadinessReport

    monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    result = probe(devices=[{"serial": "wanted", "state": "device"}], corrupted=True)
    report = SystemReadinessReport(
        overall_ready=False, blocker_count=1, passed_blocker_count=0, probes=[result], timestamp=0
    )
    helper_result = {"fix": "install_accessibility_helper", "success": True, "message": "installed"}
    with (
        patch.object(diagnose, "_cleanup_stale_locks", return_value=None),
        patch.object(diagnose, "_helper_fix", return_value=helper_result) as helper,
        patch.object(diagnose.readiness_engine, "heal_adb_keys") as heal,
        patch.object(diagnose.readiness_engine, "restart_adb_server") as restart,
    ):
        assert await diagnose._apply_safe_fixes(report, "wanted") == [helper_result]
    helper.assert_called_once_with(result, "wanted")
    heal.assert_not_called()
    restart.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("installed", [[], ["AVD"]])
async def test_empty_server_emulator_guidance_respects_policy(monkeypatch, strict, installed):
    from artemis.core.diagnostics.schema import ProbeAction
    from artemis.runtime.serial_policy import diagnostic_target

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    check = AdbDeviceProbe()
    with (
        patch.object(check, "_locate_adb", return_value="adb"),
        patch.object(check, "_locate_emulator", return_value="emulator"),
        patch.object(check, "_list_installed_avds", return_value=installed),
        patch.object(check, "_get_adb_version", return_value="adb"),
        patch.object(check, "_parse_adb_devices", return_value=[]),
        patch.object(
            adb_keys,
            "inspect_adb_keys",
            return_value=SimpleNamespace(is_corrupted=False, to_dict=lambda: {}),
        ),
        diagnostic_target("wanted"),
    ):
        result = await check.probe()
    text = str(result.actions)
    # Also handle stale or externally supplied launch actions for an absent AVD.
    legacy_action = ProbeAction(
        action_type="command",
        label="Start Default Emulator",
        payload="emulator -avd Pixel_8_API_34",
    )
    rendered = str(diagnose._render_action_lines(legacy_action, installed_avds=installed))
    if strict:
        assert "-avd" not in text and "owner" in text
        assert "owner" in rendered and "launch_avd=" not in rendered
    else:
        assert "-avd" in text and "launch_avd=" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_http_refusal_without_flag_has_no_policy_reason(monkeypatch, strict):
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with patch.object(device_pool, "validate_explicit_serial_async", return_value="absent"):
        response = await tasks.run_task(RunRequest(goal="Goal", device_serial="wanted"))
    assert response["status"] == "rejected"
    assert (response.get("reason") == "serial_required") if strict else ("reason" not in response)


@pytest.mark.parametrize("mode", ["detail", "exception"])
def test_mcp_local_validation_reason_is_persisted(monkeypatch, mode):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with (
        patch.object(
            device_pool,
            "validate_explicit_serial",
            return_value="absent" if mode == "detail" else None,
            side_effect=RuntimeError("enumeration failed") if mode == "exception" else None,
        ),
        patch.object(task_runner, "ensure_daemon_running") as daemon,
        patch.object(DeviceExecutionLock, "reserve") as reserve,
    ):
        response = task_runner.mobile_run_task("Goal", device_serial="wanted")
    status = trace_store.read_status(response["trace_id"])
    assert response["reason"] == status["reason"] == "serial_required"
    assert response["status"] == status["status"] == "failed"
    assert response["error"] == status["error"]
    daemon.assert_not_called()
    reserve.assert_not_called()


@pytest.mark.parametrize("serial", [None, ""])
def test_cli_policy_rejection_without_serial_cannot_run_locally(monkeypatch, serial):
    from artemis.interfaces.cli.commands import run

    monkeypatch.setattr(run, "ensure_video_recording_available", lambda *_: None)
    monkeypatch.setattr(run, "display_local_device_status", lambda *a, **k: None)
    with (
        patch("artemis.runtime.ensure_daemon_running", return_value=(True, "http://unused")),
        patch(
            "artemis.runtime.submit_task_to_daemon",
            return_value={
                "status": "rejected",
                "reason": "serial_required",
                "error": REQUIRE_SERIAL_MESSAGE,
            },
        ) as submit,
        patch.object(run, "execute_task", new_callable=AsyncMock) as execute,
    ):
        with pytest.raises(SystemExit) as failure:
            run.run_command("Goal", device_serial=serial)
    assert failure.value.code == 1
    assert submit.call_args.kwargs["device_serial"] == serial
    execute.assert_not_called()


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("count", [1, 2])
def test_ready_guidance_requires_serial_when_policy_enabled(monkeypatch, strict, count):
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    result = probe(devices=[{"serial": f"device-{n}", "state": "device"} for n in range(count)])
    result.status = ProbeStatus.PASS
    text = " ".join(_diagnostic_steps([result], target="device-0"))
    assert "Environment is ready" in text
    if strict:
        assert "required" in text.lower() and "when more than one" not in text
    else:
        assert "when more than one device is attached" in text


@pytest.mark.parametrize("remote", [False, True])
def test_doctor_corrupt_key_footer_respects_endpoint(monkeypatch, remote):
    from io import StringIO
    from rich.console import Console
    from artemis.interfaces.cli.commands import doctor

    if remote:
        monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    stream = StringIO()
    doctor._render_footer(
        Console(file=stream, width=160, color_system=None), "blocked", [probe(corrupted=True)]
    )
    text = stream.getvalue()
    if remote:
        assert "doctor --fix" not in text and "owner" in text
    else:
        assert "doctor --fix" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("count", [0, 1, 2])
async def test_strict_guidance_and_extras_cover_device_counts(monkeypatch, strict, count):
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    result = probe(devices=[{"serial": f"device-{n}", "state": "device"} for n in range(count)])
    monkeypatch.setattr(diagnose, "_hierarchy_backend", lambda: "helper")
    monkeypatch.setattr(diagnose, "_task_state", lambda: {"active": [], "queued": []})
    monkeypatch.setattr(diagnose, "_emulator_status", lambda: None)
    with (
        patch.object(diagnose, "_busy_step", return_value=None) as busy,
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
                ok=True,
                action="installed",
                installed_version=1,
                bundled_version=1,
                enabled=True,
                error=None,
            ),
        ) as provision,
        patch.object(
            diagnose.readiness_engine, "launch_emulator", return_value={"status": "starting"}
        ) as launch,
    ):
        steps = diagnose._device_steps(
            result,
            attempt_fix=True,
            requested_device=None,
            emulator=None,
            launch_requested=False,
            tasks={"active": [], "queued": []},
        )
        assert busy.call_args.args[1] == ("device-0" if count == 1 and not strict else None)
        text = " ".join(steps)
        if strict:
            assert "device_serial" in text and "launch_avd=" not in text
            if count == 0:
                assert "owner" in text
        elif count == 0:
            assert 'launch_avd="AVD"' in text
        target = diagnose._helper_target(result, None)
        fixed = diagnose._helper_fix(result, None)
        device_probe = await diagnose._run_device_probe(result, None)
        if strict:
            assert target is None and fixed["skipped"] and device_probe["skipped"]
            for mock in [smoke, status, provision]:
                mock.assert_not_called()
        else:
            assert target == ("device-0" if count == 1 else None)
            if count:
                smoke.assert_awaited_once_with("device-0" if count == 1 else None)
            if count == 1:
                provision.assert_called_once_with("device-0")
        _, launch_steps = await diagnose._handle_launch_avd("AVD", result)
        if strict:
            launch.assert_not_called()
            assert "owner" in str(launch_steps) and "device_serial" in str(launch_steps)
        else:
            launch.assert_awaited_once_with("AVD")
    emulator = {"status": "booting", "avd_name": "AVD"}
    next_steps = " ".join(_diagnostic_steps([result], emulator=emulator))
    if strict:
        assert "device_serial" in next_steps and "Wait about 60" not in next_steps
    elif count == 0:
        assert "Wait about 60" in next_steps


def test_mcp_documentation_qualifies_automatic_selection():
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    for file in ["mcp_server/rules.md", "mcp_server/README.md"]:
        text = (root / file).read_text()
        line = next(line for line in text.splitlines() if "**Automatic Device Selection**" in line)
        assert "ARTEMIS_REQUIRE_SERIAL" in line and "required" in line.lower()
    text = (root / "README.md").read_text()
    assert "always forwards" in text and "artemis batch" in text and "strict daemon" in text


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


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("line_ending", [None, "\r\n"])
def test_init_is_base_wizard_with_only_device_step_disabled(
    monkeypatch, tmp_path, capsys, strict, count, existing, line_ending
):
    from artemis.interfaces.cli.commands import init, mcp
    from mcp_server.utils import env_utils

    path = tmp_path / ".env"
    if existing:
        path.write_text("ADB_PORT=15037\nARTEMIS_REQUIRE_SERIAL=1\nADB_DEVICE_SERIAL=old\n")
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")

    write_text = type(path).write_text

    def write_env(destination, contents, *args, **kwargs):
        if destination == path:
            kwargs["newline"] = line_ending
        return write_text(destination, contents, *args, **kwargs)

    monkeypatch.setattr(type(path), "write_text", write_env)

    def answer(question, **_):
        if question.startswith("Enter"):
            return "key"
        if "IDE" in question:
            return "6"
        return "2" if "device index" in question else "1"

    with (
        patch.object(init, "get_env_file", return_value=path),
        patch.object(init.Prompt, "ask", side_effect=answer) as prompt,
        patch.object(init.shutil, "which", return_value="adb") as which,
        patch.object(
            init.subprocess,
            "run",
            return_value=SimpleNamespace(
                stdout="List of devices attached\n"
                + "".join(f"device-{n} device\n" for n in range(count))
            ),
        ) as adb,
        patch.object(mcp, "install_mcp_config", return_value=["mock-config"]) as install,
        patch.object(env_utils, "get_project_root", return_value="/unused"),
        patch.object(env_utils, "resolve_python_executable", return_value="/unused/python"),
    ):
        init.init_command()
        output = capsys.readouterr().out
        contents = path.read_text(encoding="utf-8")
        questions = [call.args[0] for call in prompt.call_args_list]
        assert any(q.startswith("Enter") for q in questions)
        assert any("IDE" in q for q in questions)
        install.assert_called_once_with("codex", "/unused/python", "/unused")
        if strict:
            adb.assert_not_called()
            which.assert_not_called()
            assert not any("device index" in q for q in questions)
            assert "ADB_DEVICE_SERIAL" not in contents
            assert "ARTEMIS_REQUIRE_SERIAL" in output and "skipped" in output.lower()
            assert "--device-serial <serial>" in output
            assert "ADB_HOST=127.0.0.1\nADB_PORT=5037" in contents
            assert "GEMINI_API_KEY=key" in contents
        else:
            serial_setting = (
                f"ADB_DEVICE_SERIAL=device-{0 if count == 1 else 1}"
                if count
                else "# ADB_DEVICE_SERIAL=emulator-5554"
            )
            # Portable output snapshot from ad4a547; the saved-base comparison is external.
            expected = "# ==============================================================================\n# ☕ ARTEMIS Environment Configuration (Generated by 'artemis init')\n# ==============================================================================\nGEMINI_API_KEY=key\n\n# Android Device Configuration\nADB_HOST=127.0.0.1\nADB_PORT=5037\n{serial_setting}\n\n# Execution Defaults\nARTEMIS_DEFAULT_PROFILE=pro\nARTEMIS_DEFAULT_MODEL=gemini-2.5-flash\nARTEMIS_TRACES_DIR=./traces\n"
            assert contents == expected.replace("{serial_setting}", serial_setting)
            assert questions == [
                "Select provider",
                "Enter GEMINI_API_KEY",
                *(["Select device index"] if count > 1 else []),
                "Select IDE for MCP auto-install",
            ]
            assert ("Auto-selected device: device-0" in output) == (count == 1)
            assert (
                "Artemis will auto-detect your device when you connect it later." in output
            ) == (count == 0)


SKIP_ACTIONS = {
    "remote_lifecycle": "owner",
    "serial_required": "Pass device_serial",
    "helper_apk_missing": "Build the bundled helper APK",
    "device_busy": "Wait for the task on the requested device",
    "lifecycle_locked": "Wait for active device tasks",
}


@pytest.mark.parametrize("reason", [*SKIP_ACTIONS, "future_reason", None])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("remote", [False, True])
def test_skip_action_depends_on_reason_not_environment(monkeypatch, reason, strict, remote):
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    if remote:
        monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    fix = {"fix": "test_fix", "skipped": True, "success": False, "message": "specific prerequisite"}
    if reason is not None:
        fix["skip_reason"] = reason
    steps = _diagnostic_steps([], fixes=[fix])
    text = next(s for s in steps if s.startswith("Auto-fix "))
    legacy = (
        not strict
        and not remote
        and reason in {"helper_apk_missing", "device_busy", "lifecycle_locked"}
    )
    if legacy:
        assert text == "Auto-fix test_fix did not help: specific prerequisite"
        assert steps[-1] == "After each fix, call mobile_diagnose again until verdict is 'ready'."
    else:
        assert len(steps) == 1
        assert "not attempted: specific prerequisite" in text
        if reason in SKIP_ACTIONS:
            assert "Action:" in text and SKIP_ACTIONS[reason] in text
            if reason in {"helper_apk_missing", "device_busy", "lifecycle_locked"}:
                assert "shared server connection" not in text and "Pass device_serial" not in text
        else:
            assert "Action:" not in text


@pytest.mark.parametrize("reason", [*SKIP_ACTIONS, "future_reason", None])
def test_public_fix_preserves_machine_skip_reason(reason):
    result = {"success": False, "skipped": True, "message": "why"}
    if reason is not None:
        result["skip_reason"] = reason
    public = diagnose._public_fix_result("test", result)
    if reason is not None:
        assert public["skip_reason"] == reason
    else:
        assert "skip_reason" not in public


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", list(SKIP_ACTIONS))
async def test_skip_producers_emit_reason(monkeypatch, reason):
    from artemis.core.diagnostics.schema import SystemReadinessReport

    monkeypatch.setattr(diagnose, "_hierarchy_backend", lambda: "helper")
    monkeypatch.setattr(
        diagnose,
        "_task_state",
        lambda: {"active": [{"device": "wanted"}] if reason == "device_busy" else [], "queued": []},
    )
    ready = reason in {"helper_apk_missing", "device_busy", "serial_required"}
    result = probe(devices=[{"serial": "wanted", "state": "device"}] if ready else [])
    if reason == "serial_required":
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    elif reason == "remote_lifecycle":
        monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    elif reason in {"helper_apk_missing", "device_busy"}:
        # These are remote device prerequisites, not server connectivity problems.
        monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    else:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    report = SystemReadinessReport(
        overall_ready=False, blocker_count=1, passed_blocker_count=0, probes=[result], timestamp=0
    )
    with (
        patch.object(diagnose, "_cleanup_stale_locks", return_value=None),
        patch.object(
            diagnose,
            "_helper_status",
            return_value={
                "installed": False,
                "bundled_apk_present": reason != "helper_apk_missing",
            },
        ),
        patch.object(
            DeviceExecutionLock,
            "get_active_owners",
            return_value={"lock": object()} if reason == "lifecycle_locked" else {},
        ),
        patch.object(diagnose.helper_manager, "provision") as provision,
        patch.object(diagnose.readiness_engine, "restart_adb_server") as restart,
    ):
        fixes = await diagnose._apply_safe_fixes(
            report, None if reason == "serial_required" else "wanted"
        )
    assert len(fixes) == 1 and fixes[0]["skipped"] and fixes[0]["skip_reason"] == reason
    provision.assert_not_called()
    restart.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["heal", "restart"])
async def test_remote_lifecycle_reason_reaches_public_fix(monkeypatch, operation):
    monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    with patch("subprocess.run") as run:
        result = (
            adb_keys.heal_adb_keys()
            if operation == "heal"
            else await ReadinessEngine().restart_adb_server()
        )
    run.assert_not_called()
    public = diagnose._public_fix_result(operation, result)
    assert public["skipped"] and public["skip_reason"] == "remote_lifecycle"
    text = " ".join(_diagnostic_steps([], fixes=[public]))
    assert "not attempted" in text and "owner" in text


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("remote", [False, True])
def test_timeout_guidance_never_controls_emulator_in_strict(monkeypatch, strict, remote):
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    if remote:
        monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    monkeypatch.setattr(diagnose, "_collect_logs", lambda _: {})
    monkeypatch.setattr(diagnose, "_task_state", lambda: {})
    monkeypatch.setattr(diagnose, "_emulator_status", lambda: None)
    text = " ".join(diagnose._timeout_response([])["next_steps"])
    if strict or remote:
        assert "restart the emulator" not in text
        assert "[REQUIRED]" in text and "device_serial" in text and "owner" in text
    else:
        assert "restart the emulator" in text


@pytest.mark.asyncio
async def test_strict_launch_refusal_keeps_required_marker(monkeypatch):
    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    monkeypatch.setattr(diagnose, "_emulator_status", lambda: None)
    _, steps = await diagnose._handle_launch_avd("AVD", probe())
    assert steps[0].startswith("[REQUIRED]")


def test_launch_documentation_matches_policy():
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    for file in ["mcp_server/rules.md", "mcp_server/README.md"]:
        line = next(s for s in (root / file).read_text().splitlines() if 'launch_avd="' in s)
        assert "ARTEMIS_REQUIRE_SERIAL" in line and "owner" in line
    doc = diagnose.mobile_diagnose.__doc__.split("launch_avd: ", 1)[1].split(
        "verify_credentials:", 1
    )[0]
    assert "ARTEMIS_REQUIRE_SERIAL" in doc and "owner" in doc
    attempt = " ".join(
        diagnose.mobile_diagnose.__doc__.split("attempt_fix: ", 1)[1]
        .split("device_serial:", 1)[0]
        .split()
    )
    assert "regenerate corrupted ADB RSA keys (only on the local default endpoint)" in attempt
    assert "Under ARTEMIS_REQUIRE_SERIAL, device_serial is required for helper actions." in attempt


@pytest.mark.asyncio
async def test_doctor_remote_fix_keeps_owner_reason(monkeypatch):
    from io import StringIO
    from rich.console import Console
    from artemis.interfaces.cli.commands import doctor

    monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    with (
        patch.object(DeviceExecutionLock, "cleanup_stale_locks", return_value=0),
        patch("subprocess.run") as run,
    ):
        fixes = await doctor._apply_fixes([probe(corrupted=True)])
    run.assert_not_called()
    assert "owner" in fixes[0].message and "unchanged" in fixes[0].message
    stream = StringIO()
    doctor._render_fixes(Console(file=stream, width=160, color_system=None), fixes)
    assert "owner" in stream.getvalue() and "regenerated" not in stream.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("target", [None, "wanted"])
async def test_extras_timeout_retains_lifecycle_lock_action(monkeypatch, strict, target):
    from artemis.core.diagnostics.schema import SystemReadinessReport

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    result = probe()
    report = SystemReadinessReport(
        overall_ready=False,
        blocker_count=1,
        passed_blocker_count=0,
        probes=[result],
        timestamp=0,
    )
    host = ProbeResult(
        id="integration_host",
        category=ProbeCategory.RUNTIME,
        title="Host",
        status=ProbeStatus.PASS,
        summary="Ready",
        description="Ready",
    )
    with (
        patch.object(diagnose, "collect_readiness", return_value=(report, host)),
        patch.object(diagnose, "_cleanup_stale_locks", return_value=None),
        patch.object(DeviceExecutionLock, "get_active_owners", return_value={"wanted": object()}),
        patch.object(diagnose, "_run_extras", side_effect=TimeoutError()),
        patch.object(diagnose.readiness_engine, "restart_adb_server") as restart,
        patch.object(diagnose, "_collect_logs", return_value={}),
        patch.object(diagnose, "_task_state", return_value={}),
        patch.object(diagnose, "_emulator_status", return_value=None),
    ):
        response = await diagnose.mobile_diagnose(attempt_fix=True, device_serial=target)
    restart.assert_not_called()
    assert response["verdict"] == "blocked"
    assert response["fixes_applied"][0]["skip_reason"] == "lifecycle_locked"
    assert response["fixes_applied"][0]["skipped"]
    steps = response["next_steps"]
    if strict:
        assert steps[0] == diagnose._SKIP_ACTIONS["lifecycle_locked"]
        assert "Then call mobile_diagnose again." in steps
        serial_hint = "[REQUIRED] " + diagnose._SKIP_ACTIONS["serial_required"]
        assert (serial_hint in steps) == (target is None)
        assert not re.search(r"kill-server|start-server|restart", " ".join(steps))
    else:
        assert steps[:2] == ["Run: adb kill-server", "Run: adb start-server"]
        assert "restart the emulator" in steps[-1]


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("state", ["missing", "outdated", "disabled", "unreachable"])
def test_busy_helper_guidance_waits_before_install(monkeypatch, strict, state):
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    status = {
        "serial": "wanted",
        "backend": "helper",
        "installed": state != "missing",
        "outdated": state == "outdated",
        "enabled": state != "disabled",
        "reachable": False,
        "bundled_apk_present": True,
        "installed_version": 2,
        "bundled_version": 3,
    }
    skipped = {
        "fix": "install_accessibility_helper",
        "success": False,
        "skipped": True,
        "skip_reason": "device_busy",
        "message": "Skipped: a task is running on wanted; install it after the task finishes.",
    }
    steps = diagnose._next_steps(
        [probe(devices=[{"serial": "wanted", "state": "device"}])],
        attempt_fix=True,
        fixes_applied=[skipped],
        requested_device="wanted",
        env_file=None,
        emulator=None,
        launch_steps=[],
        credentials=None,
        tasks={"active": [], "queued": []},
        device_probe=None,
        accessibility_helper=status,
    )
    fix_index = next(
        i for i, s in enumerate(steps) if s.startswith("Auto-fix install_accessibility_helper")
    )
    wait_index = next(i for i, s in enumerate(steps) if diagnose._SKIP_ACTIONS["device_busy"] in s)
    command_index = next(
        i for i, s in enumerate(steps) if "uv run artemis helper install --serial wanted" in s
    )
    assert fix_index < command_index and wait_index < command_index
    assert "after the task finishes" in steps[command_index]
    assert ("--force" in steps[command_index]) == (state == "unreachable")
    assert ("not attempted" in steps[fix_index]) if strict else ("did not help" in steps[fix_index])


@pytest.mark.parametrize("serial", [None, "", "pending", "env_pending"])
def test_cli_missing_serial_is_clean_policy_exit(monkeypatch, serial):
    from typer.testing import CliRunner
    from artemis.interfaces.cli.commands import run

    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    arguments = ["Goal"]
    if serial == "env_pending":
        monkeypatch.setenv("ADB_DEVICE_SERIAL", "pending")
    elif serial is not None:
        arguments += ["--device-serial", serial]
    app = typer.Typer(add_completion=False)
    app.command()(run.run_command)
    with (
        patch.object(run, "ensure_video_recording_available"),
        patch.object(run, "display_local_device_status") as status,
        patch("artemis.runtime.ensure_daemon_running") as daemon,
        patch.object(run, "execute_task", new_callable=AsyncMock) as local,
    ):
        result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert REQUIRE_SERIAL_MESSAGE in result.output and "Traceback" not in result.output
    status.assert_not_called()
    daemon.assert_not_called()
    local.assert_not_called()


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


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("serial", [None, "wanted"])
@pytest.mark.parametrize(
    "payload,expected_status",
    [
        ({}, 400),
        ({"goal": ""}, 400),
        ({"goals": []}, 400),
        ({"goal": 42}, 422),
        ({"goal": "Goal"}, 200),
        ({"goals": ["Goal"]}, 200),
    ],
)
async def test_http_request_validation_precedes_serial_policy(
    monkeypatch, strict, serial, payload, expected_status
):
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    app = FastAPI()
    app.include_router(tasks.router)
    payload = {**payload, **({"device_serial": serial} if serial is not None else {})}
    with (
        patch.object(device_pool, "validate_explicit_serial_async", return_value=None),
        patch.object(
            tasks.readiness_engine, "run_device_submission_probe", return_value=None
        ) as readiness,
        patch.object(
            tasks.task_queue_service, "enqueue_tasks", return_value={"status": "started"}
        ) as enqueue,
    ):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://unused"
        ) as client:
            response = await client.post("/api/run", json=payload)
    assert response.status_code == expected_status
    if expected_status == 400:
        assert response.json()["detail"] == "Either 'goal' or 'goals' list must be provided."
    if expected_status != 200:
        readiness.assert_not_called()
        enqueue.assert_not_called()
    elif strict and serial is None:
        assert response.json()["status"] == "rejected"
        assert response.json()["reason"] == "serial_required"
        readiness.assert_not_called()
        enqueue.assert_not_called()
    else:
        assert response.json()["status"] == "started"
        enqueue.assert_awaited_once()


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("serial", [None, "wanted"])
@pytest.mark.parametrize(
    "options,message",
    [
        ({"model": "invalid"}, "Invalid model"),
        ({"verification_level": "invalid"}, "Invalid verification_level"),
        ({"explorer_mode": "invalid"}, "Invalid explorer_mode"),
    ],
)
def test_mcp_input_validation_precedes_serial_policy(monkeypatch, strict, serial, options, message):
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    with (
        patch.object(task_runner.trace_store, "init_trace") as trace,
        patch.object(task_runner, "ensure_daemon_running") as daemon,
        patch.object(task_runner, "_validate_device_serial") as validate,
    ):
        with pytest.raises(ValueError, match=message):
            task_runner.mobile_run_task("Goal", device_serial=serial, **options)
    trace.assert_not_called()
    daemon.assert_not_called()
    validate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state,success,skipped",
    [
        ("healthy", True, False),
        ("repaired", True, False),
        ("failed", False, False),
        ("skipped", True, True),
    ],
)
@pytest.mark.parametrize("removed", [0, 2])
async def test_doctor_fix_outcomes_preserve_skip_and_legacy_sources(
    monkeypatch, state, success, skipped, removed
):
    from artemis.interfaces.cli.commands import doctor

    with (
        patch.object(doctor, "adb_keys_corrupted", return_value=state != "healthy"),
        patch.object(
            doctor.readiness_engine,
            "heal_adb_keys",
            return_value={
                "success": success,
                "skipped": skipped,
                "message": state,
            },
        ) as heal,
        patch.object(doctor.DeviceExecutionLock, "cleanup_stale_locks", return_value=removed),
    ):
        outcomes = await doctor._apply_fixes([])
    assert [(item.fix, item.success, item.skipped) for item in outcomes] == [
        ("heal_adb_keys", success, skipped),
        ("cleanup_stale_locks", True, False),
    ]
    if state == "healthy":
        heal.assert_not_called()
    else:
        heal.assert_awaited_once()
        assert outcomes[0].message == state
    assert not doctor.FixOutcome("legacy", True, "healthy").skipped


@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("skipped", [False, True])
def test_doctor_skipped_fix_has_neutral_mark(success, skipped):
    from io import StringIO
    from rich.console import Console
    from artemis.interfaces.cli.commands import doctor

    output = StringIO()
    doctor._render_fixes(
        Console(file=output, width=160),
        [doctor.FixOutcome("repair", success, "reason", skipped=skipped)],
    )
    text = output.getvalue()
    assert ("○" in text) == skipped
    assert ("✔" in text) == (success and not skipped)
    assert ("✖" in text) == (not success and not skipped)


@pytest.mark.asyncio
async def test_doctor_remote_key_skip_reaches_neutral_output(monkeypatch):
    from io import StringIO
    from rich.console import Console
    from artemis.interfaces.cli.commands import doctor

    monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
    with (
        patch.object(doctor, "adb_keys_corrupted", return_value=True),
        patch.object(doctor.DeviceExecutionLock, "cleanup_stale_locks", return_value=0),
        patch("subprocess.run") as run,
    ):
        outcomes = await doctor._apply_fixes([])
    run.assert_not_called()
    assert outcomes[0].skipped and outcomes[0].success
    output = StringIO()
    doctor._render_fixes(Console(file=output, width=160), outcomes[:1])
    assert "○" in output.getvalue() and "✔" not in output.getvalue()


@pytest.mark.parametrize("client", ["run", "batch"])
@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("print_failure", ["exception", "interrupt", "exit"])
@pytest.mark.parametrize("logger_failure", [False, True])
def test_cli_policy_exit_survives_rejection_print_failure(
    monkeypatch, client, strict, print_failure, logger_failure
):
    module = importlib.import_module(f"artemis.interfaces.cli.commands.{client}")
    if strict:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")

    error = {
        "exception": UnicodeEncodeError("ascii", "✖", 0, 1, "unencodable"),
        "interrupt": KeyboardInterrupt(),
        "exit": SystemExit(7),
    }[print_failure]

    def print_message(_console, message, *args, **kwargs):
        if "Task rejected" in str(message):
            raise error

    def debug_message(message, *args, **kwargs):
        if logger_failure and "Could not print task rejection" in str(message):
            raise RuntimeError("rejection logger failed")

    submit = "submit_task_to_daemon" if client == "run" else "submit_batch_to_daemon"
    execute = "execute_task" if client == "run" else "run_batch_tasks"
    with (
        patch.object(module.Console, "print", print_message),
        patch.object(module.logger, "debug", side_effect=debug_message) as debug,
        patch("artemis.runtime.ensure_daemon_running", return_value=(True, "http://unused")),
        patch(
            f"artemis.runtime.{submit}",
            return_value={"status": "rejected", "reason": "serial_required", "error": "denied"},
        ),
        patch.object(module, execute, new_callable=AsyncMock) as local,
    ):
        if client == "run":
            monkeypatch.setattr(module, "ensure_video_recording_available", lambda *_: None)
            monkeypatch.setattr(module, "display_local_device_status", lambda *a, **k: None)
        with pytest.raises(SystemExit if print_failure == "exception" else type(error)) as failure:
            if client == "run":
                module.run_command("Goal", device_serial="wanted")
            else:
                module.batch_command(goals=["Goal"])
    if print_failure == "exception":
        assert failure.value.code == 1
    else:
        assert failure.value is error
    local.assert_not_called()
    if logger_failure:
        debug.assert_not_called()


@pytest.mark.parametrize("print_failure", ["exception", "interrupt", "exit"])
@pytest.mark.parametrize("logger_failure", [False, True])
def test_cli_missing_serial_exit_survives_policy_print_failure(
    monkeypatch, print_failure, logger_failure
):
    from artemis.interfaces.cli.commands import run

    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    error = {
        "exception": UnicodeError("cannot print policy"),
        "interrupt": KeyboardInterrupt(),
        "exit": SystemExit(7),
    }[print_failure]
    with (
        patch.object(run, "ensure_video_recording_available"),
        patch.object(run.Console, "print", side_effect=error),
        patch.object(
            run.logger,
            "debug",
            side_effect=RuntimeError("rejection logger failed") if logger_failure else None,
        ) as debug,
        patch("artemis.runtime.ensure_daemon_running") as daemon,
        patch.object(run, "execute_task", new_callable=AsyncMock) as local,
    ):
        with pytest.raises(SystemExit if print_failure == "exception" else type(error)) as failure:
            run.run_command("Goal")
    if print_failure == "exception":
        assert failure.value.code == 1
    else:
        assert failure.value is error
    daemon.assert_not_called()
    local.assert_not_called()
    if logger_failure:
        debug.assert_not_called()


@pytest.mark.parametrize(
    "host,port",
    [
        ("http://bad", 5037),
        ("127.0.0.1", 0),
        ("127.0.0.1", -1),
        ("127.0.0.1", 65536),
        ("127.0.0.1", "bad"),
    ],
)
def test_malformed_settings_deny_lifecycle_without_raising(monkeypatch, host, port):
    from artemis.runtime.adb_endpoint import local_adb_server_control_allowed

    monkeypatch.setattr(settings, "ADB_HOST", host)
    monkeypatch.setattr(settings, "ADB_PORT", port)
    assert local_adb_server_control_allowed() is False


@pytest.mark.parametrize("state", ["remote", "repaired", "failed", "healthy"])
def test_doctor_fix_json_preserves_skip_metadata(monkeypatch, state):
    from typer.testing import CliRunner
    from artemis.interfaces.cli.main import app
    from artemis.interfaces.cli.commands import doctor

    if state == "remote":
        monkeypatch.setenv("ANDROID_ADB_SERVER_PORT", "15037")
        heal = AsyncMock(wraps=doctor.readiness_engine.heal_adb_keys)
        message = "Remote ADB is managed by its owner; local key files are unchanged."
    else:
        message = "repair result"
        heal = AsyncMock(return_value={"success": state != "failed", "message": message})
    if state == "healthy":
        message = "ADB authentication keys are healthy; nothing to repair."
    row = doctor.ExtraRow("test", "Test", "pass", "", "Ready", "")
    with (
        patch.object(doctor, "_collect", return_value=[probe(corrupted=state != "healthy")]),
        patch.object(doctor.readiness_engine, "heal_adb_keys", heal),
        patch.object(doctor.DeviceExecutionLock, "cleanup_stale_locks", return_value=0),
        patch.object(doctor, "_npm_row", return_value=row),
        patch.object(doctor, "_showcase_row", return_value=row),
        patch.object(doctor, "_helper_row", return_value=None),
        patch("subprocess.run") as run,
    ):
        result = CliRunner().invoke(app, ["doctor", "--fix", "--json"])
    assert result.exit_code == 1, result.output  # The unchanged WARN probe remains blocked.
    document = json.loads(result.output)
    expected = {
        "fix": "heal_adb_keys",
        "success": state != "failed",
        "message": message,
        "skipped": state == "remote",
    }
    if state == "remote":
        expected["skip_reason"] = "remote_lifecycle"
    assert document["fixes"][0] == expected
    assert document["fixes"][1] == {
        "fix": "cleanup_stale_locks",
        "success": True,
        "message": "No stale device locks or queue tickets found.",
        "skipped": False,
    }
    if state == "healthy":
        heal.assert_not_called()
    else:
        heal.assert_awaited_once()
    run.assert_not_called()


def test_run_cli_cancels_the_task_when_interrupted_before_the_daemon_answers(monkeypatch):
    module = importlib.import_module("artemis.interfaces.cli.commands.run")
    monkeypatch.setattr(module, "ensure_video_recording_available", lambda *_: None)
    monkeypatch.setattr(module, "display_local_device_status", lambda *a, **k: None)
    with (
        patch("artemis.runtime.ensure_daemon_running", return_value=(True, "http://daemon")),
        patch("artemis.runtime.submit_task_to_daemon", side_effect=KeyboardInterrupt),
        patch("artemis.runtime.stop_task_on_daemon") as stop,
        patch.object(module, "execute_task", new_callable=AsyncMock) as local,
    ):
        with pytest.raises(SystemExit) as interrupted:
            module.run_command("Goal", device_serial="wanted", session_id="sid-1")

    assert interrupted.value.code == 130
    stop.assert_called_once_with("sid-1", base_url="http://daemon")
    local.assert_not_called()


def test_run_cli_never_stops_by_a_blank_session_id(monkeypatch):
    """A blank --session-id must not reach /api/stop as "stop whatever is running"."""
    module = importlib.import_module("artemis.interfaces.cli.commands.run")
    monkeypatch.setattr(module, "ensure_video_recording_available", lambda *_: None)
    monkeypatch.setattr(module, "display_local_device_status", lambda *a, **k: None)
    with (
        patch("artemis.runtime.ensure_daemon_running", return_value=(True, "http://daemon")),
        patch("artemis.runtime.submit_task_to_daemon", side_effect=KeyboardInterrupt) as submit,
        patch("artemis.runtime.stop_task_on_daemon") as stop,
    ):
        with pytest.raises(SystemExit):
            module.run_command("Goal", device_serial="wanted", session_id="  ")

    submitted = submit.call_args.kwargs["session_id"]
    assert submitted.strip()
    assert stop.call_args.args[0] == submitted


def test_run_cli_exits_instead_of_running_locally_when_the_daemon_says_cancelled(monkeypatch):
    module = importlib.import_module("artemis.interfaces.cli.commands.run")
    monkeypatch.setattr(module, "ensure_video_recording_available", lambda *_: None)
    monkeypatch.setattr(module, "display_local_device_status", lambda *a, **k: None)
    response = {"status": "cancelled", "tasks": [], "enqueued_count": 0}
    with (
        patch("artemis.runtime.ensure_daemon_running", return_value=(True, "http://daemon")),
        patch("artemis.runtime.submit_task_to_daemon", return_value=response),
        patch.object(module, "execute_task", new_callable=AsyncMock) as local,
    ):
        with pytest.raises(SystemExit) as stopped:
            module.run_command("Goal", device_serial="wanted", session_id="sid-1")

    assert stopped.value.code == 130
    local.assert_not_called()


@pytest.mark.parametrize("path", ["submit_interrupt", "cancelled_response", "wait_interrupt"])
@pytest.mark.parametrize(
    "failure",
    [
        "print_oserror",
        "print_interrupt",
        "print_exit",
        "stop_oserror",
        "stop_interrupt",
        "stop_refused",
    ],
)
def test_run_cli_cancellation_exits_130_whatever_the_console_or_stop_raises(
    monkeypatch, path, failure
):
    """A cancelled daemon task exits 130, never runs locally, and is stopped before any output."""
    module = importlib.import_module("artemis.interfaces.cli.commands.run")
    monkeypatch.setattr(module, "ensure_video_recording_available", lambda *_: None)
    monkeypatch.setattr(module, "display_local_device_status", lambda *a, **k: None)
    # Rich itself turns a broken stdout pipe into SystemExit(1) (Console.on_broken_pipe).
    error = {
        "print_oserror": BrokenPipeError(32, "Broken pipe"),
        "print_interrupt": KeyboardInterrupt(),
        "print_exit": SystemExit(1),
        "stop_oserror": ConnectionRefusedError(61, "Connection refused"),
        "stop_interrupt": KeyboardInterrupt(),
    }.get(failure)
    events: list[str] = []
    cancelling = False

    def print_message(_console, message, *args, **kwargs):
        if cancelling:
            events.append("print")
            if failure.startswith("print"):
                raise error

    def stop(*_args, **_kwargs):
        events.append("stop")
        if error is not None and failure.startswith("stop"):
            raise error
        # stop_task_on_daemon reports an undelivered stop as False, without raising.
        return failure != "stop_refused"

    def interrupt(*_args, **_kwargs):
        nonlocal cancelling
        cancelling = True
        raise KeyboardInterrupt

    def cancelled_response(*_args, **_kwargs):
        nonlocal cancelling
        cancelling = True
        return {"status": "cancelled", "tasks": [], "enqueued_count": 0}

    submit = {
        "submit_interrupt": interrupt,
        "cancelled_response": cancelled_response,
        "wait_interrupt": lambda *a, **k: {"tasks": [{"session_id": "sid-1"}]},
    }[path]
    with (
        patch.object(module.Console, "print", print_message),
        patch("artemis.runtime.ensure_daemon_running", return_value=(True, "http://daemon")),
        patch("artemis.runtime.submit_task_to_daemon", side_effect=submit),
        patch("artemis.runtime.wait_for_daemon_task", side_effect=interrupt),
        patch("artemis.runtime.stop_task_on_daemon", side_effect=stop) as stop_call,
        patch.object(module, "execute_task", new_callable=AsyncMock) as local,
    ):
        with pytest.raises(SystemExit) as cancelled:
            module.run_command("Goal", device_serial="wanted", session_id="sid-1")

    assert cancelled.value.code == 130
    local.assert_not_called()
    if path == "cancelled_response":
        stop_call.assert_not_called()
        assert events == ["print"]
    else:
        stop_call.assert_called_once_with("sid-1", base_url="http://daemon")
        raised_by_stop = error is not None and failure.startswith("stop")
        assert events == (["stop"] if raised_by_stop else ["stop", "print"])


def test_mcp_does_not_start_a_local_worker_for_a_cancelled_submission():
    response = {"status": "cancelled", "tasks": []}
    with (
        patch.object(task_runner, "ensure_daemon_running", return_value=(True, "http://unused")),
        patch.object(task_runner, "submit_task_to_daemon", return_value=response),
        patch.object(task_runner, "_validate_device_serial", return_value=None),
        patch.object(task_runner.subprocess, "Popen") as spawn,
    ):
        result = task_runner.mobile_run_task("Goal", device_serial="wanted")

    assert result["status"] == "cancelled"
    spawn.assert_not_called()
