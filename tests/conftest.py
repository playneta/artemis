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

"""Repository-wide pytest fixtures and classification helpers.

The default test paths contain only deterministic tests.  Tests under the
integration and end-to-end trees remain directly runnable, and receive stable
markers here so callers can select them without relying on filename patterns.
"""

import os
from pathlib import Path

import pytest

_DAEMON_ENV_NAMES = (
    "ARTEMIS_DAEMON_PORT",
    "ARTEMIS_DAEMON_HOST",
    "ARTEMIS_IPC_PORT",
    "ARTEMIS_SERVER_HOST",
    "ANTIGRAVITY_SIDECAR_WEB_PORT",
    "ARTEMIS_LIFECYCLE_TOKEN",
    "ARTEMIS_UVICORN_RELOAD_PARENT_PID",
)

# Collection imports Artemis modules before fixtures run. Remove shell-level
# daemon routing before those imports create compatibility aliases and tokens.
for _daemon_env_name in _DAEMON_ENV_NAMES:
    os.environ.pop(_daemon_env_name, None)


@pytest.fixture(autouse=True)
def _isolate_daemon_environment(monkeypatch):
    """Prevent a developer shell's daemon endpoint from leaking between tests."""
    for name in _DAEMON_ENV_NAMES:
        monkeypatch.setenv(name, os.environ.get(name, ""))
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _isolate_adb_keys(monkeypatch, tmp_path):
    """Confine key paths and restore endpoint environment, including absent keys."""
    from artemis.core.diagnostics import adb_keys

    # Track absent endpoint keys too, before activation can create them.
    for name in ("ADB_HOST", "ADB_PORT", "ADB_SERVER_SOCKET", "ARTEMIS_ADB_ENDPOINT_ID"):
        value = os.environ.get(name)
        monkeypatch.setenv(name, value if value is not None else "")
        if value is None:
            monkeypatch.delenv(name)

    monkeypatch.setenv("ADB_VENDOR_KEYS", str(tmp_path / ".android" / "adbkey"))
    original_key_paths = adb_keys.get_adb_key_paths

    def guarded_key_paths():
        paths = original_key_paths()
        if any(not path.resolve().is_relative_to(tmp_path.resolve()) for path in paths):
            pytest.fail(f"ADB key paths outside tmp_path: {paths!r}")
        return paths

    monkeypatch.setattr(adb_keys, "get_adb_key_paths", guarded_key_paths)


@pytest.fixture
def mock_driver():
    """Provide an isolated mock mobile driver."""
    from artemis.drivers.mock.mock_driver import MockDeviceDriver

    return MockDeviceDriver(device_id="fixture-mock-device", width=1080, height=2400)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Attach test-layer markers according to the owning test directory."""
    for item in items:
        parts = Path(str(item.path)).parts
        if "integration" in parts:
            item.add_marker(pytest.mark.integration)
        if "e2e" in parts:
            item.add_marker(pytest.mark.e2e)
