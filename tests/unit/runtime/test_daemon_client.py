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

import json
from unittest.mock import MagicMock, patch
import pytest

from artemis.runtime.daemon_client import (
    ensure_daemon_running,
    is_daemon_running,
    is_standalone_forced,
    spawn_daemon,
    submit_task_to_daemon,
)


def test_is_standalone_forced(monkeypatch):
    monkeypatch.delenv("ARTEMIS_STANDALONE", raising=False)
    assert is_standalone_forced() is False

    monkeypatch.setenv("ARTEMIS_STANDALONE", "1")
    assert is_standalone_forced() is True

    monkeypatch.setenv("ARTEMIS_STANDALONE", "true")
    assert is_standalone_forced() is True

    monkeypatch.setenv("ARTEMIS_STANDALONE", "0")
    assert is_standalone_forced() is False


def test_is_daemon_running_success():
    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        assert is_daemon_running() is True


def test_is_daemon_running_failure():
    with patch("urllib.request.urlopen", side_effect=OSError("Connection refused")):
        assert is_daemon_running() is False


def test_spawn_daemon(tmp_path):
    import sys

    mock_proc = MagicMock()
    mock_proc.pid = 54321
    with (
        patch("subprocess.Popen", return_value=mock_proc) as mock_popen,
        patch(
            "artemis.runtime.daemon_client.daemon_log_path",
            return_value=tmp_path / "daemon-8000.log",
        ),
    ):
        proc = spawn_daemon(host="127.0.0.1", port=9123)
        assert proc is mock_proc
        assert mock_popen.called
        # The daemon must launch via `python -m`, never through the console-script
        # shim (a resident artemis.exe would block uv sync reinstalls on Windows).
        cmd = mock_popen.call_args.args[0]
        assert cmd[0] == sys.executable
        assert cmd[1:3] == ["-m", "apps.admin_console.server"]
        assert cmd[3:] == ["--host", "127.0.0.1", "--port", "9123"]
        assert mock_popen.call_args.kwargs["env"]["ARTEMIS_DAEMON_PORT"] == "9123"


@pytest.mark.parametrize("daemon_port", [8000, 8001])
def test_spawn_daemon_drops_inherited_ipc_port(tmp_path, monkeypatch, daemon_port):
    monkeypatch.setenv("ARTEMIS_IPC_PORT", "49152")
    mock_proc = MagicMock(pid=54321)
    with (
        patch("subprocess.Popen", return_value=mock_proc) as mock_popen,
        patch(
            "artemis.runtime.daemon_client.daemon_log_path",
            return_value=tmp_path / f"daemon-{daemon_port}.log",
        ),
    ):
        assert spawn_daemon(host="127.0.0.1", port=daemon_port) is mock_proc

    child_env = mock_popen.call_args.kwargs["env"]
    assert child_env["ARTEMIS_DAEMON_PORT"] == str(daemon_port)
    assert "ARTEMIS_IPC_PORT" not in child_env


def test_ensure_daemon_running_when_already_active():
    with patch("artemis.runtime.daemon_client.is_daemon_running", return_value=True):
        ok, base_url = ensure_daemon_running(host="127.0.0.1", port=8000)
        assert ok is True
        assert base_url == "http://127.0.0.1:8000"


def test_ensure_daemon_running_standalone_override(monkeypatch):
    monkeypatch.setenv("ARTEMIS_STANDALONE", "1")
    ok, base_url = ensure_daemon_running()
    assert ok is False
    assert base_url is None


def test_ensure_daemon_running_auto_spawns():
    with (
        patch("artemis.runtime.daemon_client.is_daemon_running", side_effect=[False, True]),
        patch("artemis.runtime.daemon_client.spawn_daemon") as mock_spawn,
    ):
        ok, base_url = ensure_daemon_running(timeout=1.0, wait_ready=True)
        assert ok is True
        assert base_url == "http://127.0.0.1:8000"
        mock_spawn.assert_called_once()


def test_submit_task_to_daemon():
    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.read.return_value = b'{"status": "queued", "tasks": [{"session_id": "test-sess"}]}'
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
        res = submit_task_to_daemon(
            "test goal",
            profile="flash",
            device_serial="pixel-8",
            session_id="custom-sess-789",
            ingress="mcp",
            conversation_id="conv-123",
        )
        assert res is not None
        assert res["status"] == "queued"
        assert res["tasks"][0]["session_id"] == "test-sess"

        # Verify request payload
        req = mock_urlopen.call_args[0][0]
        data = json.loads(req.data.decode("utf-8"))
        assert data["goal"] == "test goal"
        assert data["profile"] == "flash"
        assert data["device_serial"] == "pixel-8"
        assert data["session_id"] == "custom-sess-789"
        assert data["ingress"] == "mcp"
        assert data["conversation_id"] == "conv-123"


def _daemon_ok_response(body: bytes) -> MagicMock:
    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.read.return_value = body
    mock_resp.__enter__.return_value = mock_resp
    return mock_resp


def test_submit_task_to_daemon_forwards_pro_tuning_knobs():
    mock_resp = _daemon_ok_response(b'{"status": "queued", "tasks": [{"session_id": "s1"}]}')
    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
        submit_task_to_daemon(
            "audit goal",
            profile="pro",
            verification_level="strict",
            explorer_mode="ultra",
        )
        data = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
    # JSON field names match RunRequest on /api/run.
    assert data["verification_level"] == "strict"
    assert data["explorer_mode"] == "ultra"


def test_submit_task_to_daemon_pro_tuning_defaults_to_null():
    mock_resp = _daemon_ok_response(b'{"status": "queued", "tasks": [{"session_id": "s1"}]}')
    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
        submit_task_to_daemon("plain goal", profile="flash")
        data = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
    assert data["verification_level"] is None
    assert data["explorer_mode"] is None


def test_submit_batch_to_daemon_forwards_pro_tuning_knobs():
    from artemis.runtime.daemon_client import submit_batch_to_daemon

    mock_resp = _daemon_ok_response(
        b'{"status": "queued", "tasks": [{"session_id": "a"}, {"session_id": "b"}]}'
    )
    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
        res = submit_batch_to_daemon(
            ["goal a", "goal b"],
            profile="pro",
            verification_level="checkpoints",
            explorer_mode="pro",
        )
        data = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
    assert res is not None and len(res["tasks"]) == 2
    assert data["goals"] == ["goal a", "goal b"]
    assert data["verification_level"] == "checkpoints"
    assert data["explorer_mode"] == "pro"


def test_stop_task_on_daemon():
    from artemis.runtime.daemon_client import stop_task_on_daemon

    mock_resp = MagicMock()
    mock_resp.status = 200
    mock_resp.read.return_value = b'{"status": "stopped", "session_id": "test-sess-stop"}'
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
        assert stop_task_on_daemon("test-sess-stop") is True
        req = mock_urlopen.call_args[0][0]
        data = json.loads(req.data.decode("utf-8"))
        assert data["session_id"] == "test-sess-stop"

    mock_resp.read.return_value = b'{"status": "no_running_task"}'
    with patch("urllib.request.urlopen", return_value=mock_resp):
        assert stop_task_on_daemon("non-existent-sess") is False


def _submit_both(monkeypatch, env, serial, **kwargs):
    """Return the urlopen timeouts of a single and a batch submission."""
    from artemis.runtime.daemon_client import submit_batch_to_daemon

    if env is None:
        monkeypatch.delenv("ARTEMIS_REQUIRE_SERIAL", raising=False)
    else:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", env)
    seen = []
    for call in (
        lambda: submit_task_to_daemon("goal", device_serial=serial, **kwargs),
        lambda: submit_batch_to_daemon(["a", "b"], device_serial=serial, **kwargs),
    ):
        with patch("urllib.request.urlopen", return_value=_daemon_ok_response(b"{}")) as urlopen:
            call()
        seen.append(urlopen.call_args.kwargs["timeout"])
    return seen


@pytest.mark.parametrize(
    ("env", "serial", "expected"),
    [
        (None, None, 15.0),
        (None, "pixel-8", 30.0),  # the daemon may be strict even if this client is not
        ("1", None, 30.0),
        ("1", "pixel-8", 30.0),
    ],
)
def test_submit_wait_follows_serial_policy_and_explicit_serial(monkeypatch, env, serial, expected):
    assert _submit_both(monkeypatch, env, serial) == [expected, expected]


@pytest.mark.parametrize("env", [None, "1"])
def test_submit_explicit_timeout_wins_for_single_and_batch(monkeypatch, env):
    assert _submit_both(monkeypatch, env, "pixel-8", timeout=5.0) == [5.0, 5.0]


def test_client_wait_covers_the_whole_api_run_adb_budget(monkeypatch):
    """/api/run: serial validation (cold), submission probe, re-validation (hot, strict)."""
    from artemis.core.diagnostics.probes import adb_probe
    from artemis.runtime import daemon_client
    from artemis.runtime.device_pool import DevicePool

    monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", "1")
    pool = DevicePool()
    pool._warmed = True
    # A warmed pool must not cut adb off earlier than the probe allows.
    assert pool._current_query_timeout() >= adb_probe.submission_adb_timeout()
    probe_budget = adb_probe.SUBMISSION_ADB_CALLS_MAX * adb_probe.submission_adb_timeout()
    run_budget = DevicePool.COLD_QUERY_TIMEOUT + probe_budget + pool._current_query_timeout()
    assert run_budget == 24.0
    assert run_budget < daemon_client.submit_timeout()


@pytest.mark.parametrize(("env", "answered"), [("1", True), (None, False)])
@pytest.mark.asyncio
async def test_warmed_pool_waits_as_long_as_the_probe_when_serial_is_required(
    monkeypatch, env, answered
):
    """The re-validation after the probe must accept an adb that answers within the probe's limit."""
    import asyncio

    from artemis.runtime.device_pool import DevicePool

    if env is None:
        monkeypatch.delenv("ARTEMIS_REQUIRE_SERIAL", raising=False)
    else:
        monkeypatch.setenv("ARTEMIS_REQUIRE_SERIAL", env)
    # Same ratio as 2 s / 3 s / 4 s, scaled down: the adb answers after 0.15 s.
    monkeypatch.setattr(DevicePool, "HOT_QUERY_TIMEOUT", 0.05)
    monkeypatch.setattr(DevicePool, "HOT_QUERY_TIMEOUT_REQUIRE_SERIAL", 5.0)

    class SlowAdb:
        returncode = 0

        def kill(self):
            pass

        async def communicate(self):
            await asyncio.sleep(0.15)
            return b"List of devices attached\nemu-1\tdevice\n", b""

    async def fake_exec(*args, **kwargs):
        return SlowAdb()

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    pool = DevicePool(adb_path="adb")
    pool._warmed = True

    devices = await pool.try_list_devices_async()

    assert (devices is not None) is answered
