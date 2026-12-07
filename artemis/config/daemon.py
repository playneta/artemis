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

"""Daemon endpoint configuration shared by clients, servers, and state paths."""

from __future__ import annotations

import os
from typing import Final

DEFAULT_DAEMON_PORT: Final = 8000
_FROM_ENV = object()


def get_daemon_port(value: int | str | None | object = _FROM_ENV) -> int:
    """Return a validated daemon HTTP port.

    An unset, empty, or whitespace-only ``ARTEMIS_DAEMON_PORT`` keeps the
    historical port 8000. Invalid configured values fail when a caller needs
    the port; importing Artemis remains safe because module-level compatibility
    aliases do not eagerly validate the environment.
    """
    raw = os.getenv("ARTEMIS_DAEMON_PORT") if value is _FROM_ENV else value
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return DEFAULT_DAEMON_PORT
    if isinstance(raw, bool):
        raise ValueError("ARTEMIS_DAEMON_PORT must be an integer from 1 to 65535")
    try:
        port = int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"ARTEMIS_DAEMON_PORT must be an integer from 1 to 65535; got {raw!r}"
        ) from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"ARTEMIS_DAEMON_PORT must be an integer from 1 to 65535; got {raw!r}")
    return port


def get_import_safe_daemon_port() -> int:
    """Resolve a module-level compatibility alias without making import fail."""
    try:
        return get_daemon_port()
    except ValueError:
        return DEFAULT_DAEMON_PORT
