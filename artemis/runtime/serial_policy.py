"""Opt-in explicit device binding for shared ADB servers."""

from contextlib import contextmanager
from contextvars import ContextVar
import os


SERIAL_REQUIRED_REASON = "serial_required"
REQUIRE_SERIAL_MESSAGE = "ARTEMIS_REQUIRE_SERIAL is set: pass device_serial"
diagnostic_serial: ContextVar[str | None] = ContextVar("diagnostic_serial", default=None)


def require_serial_enabled() -> bool:
    return os.environ.get("ARTEMIS_REQUIRE_SERIAL", "").lower() in ("1", "true", "yes")


def require_device_serial(serial: str | None) -> str | None:
    """Validate explicit arguments; preserve legacy values when the policy is off."""
    if not require_serial_enabled():
        return serial
    clean = serial.strip() if serial else ""
    if clean.lower() in ("", "pending", "any", "default-device"):
        raise ValueError(REQUIRE_SERIAL_MESSAGE)
    return clean


@contextmanager
def diagnostic_target(serial: str | None):
    """Scope a diagnostic call's explicit serial without changing UI preferences."""
    if not require_serial_enabled():
        yield
        return
    token = diagnostic_serial.set(serial)
    try:
        yield
    finally:
        diagnostic_serial.reset(token)
