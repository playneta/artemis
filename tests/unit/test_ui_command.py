# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import io
import os
import subprocess
import sys

import pytest
from rich.console import Console

from artemis.interfaces.cli.commands import ui
from artemis.interfaces.cli.commands.ui import (
    _npm_install_required,
    _resolve_npm_executable,
    _run_build_step,
    _showcase_build_required,
    ensure_showcase_built,
)


def test_resolve_npm_executable_prefers_windows_command_shim(monkeypatch):
    paths = {
        "npm.cmd": r"C:\Program Files\nodejs\npm.cmd",
        "npm.exe": None,
        "npm": r"C:\Program Files\nodejs\npm.cmd",
    }
    monkeypatch.setattr(ui.shutil, "which", paths.get)

    assert _resolve_npm_executable("win32") == paths["npm.cmd"]


def test_resolve_npm_executable_uses_npm_on_posix(monkeypatch):
    monkeypatch.setattr(
        ui.shutil,
        "which",
        lambda command: "/usr/local/bin/npm" if command == "npm" else None,
    )

    assert _resolve_npm_executable("linux") == "/usr/local/bin/npm"


def test_showcase_build_required_when_source_is_newer(tmp_path):
    showcase_dir = tmp_path / "showcase_ui"
    source_file = showcase_dir / "src" / "app" / "agent.service.ts"
    built_index = showcase_dir / "dist" / "frontend" / "browser" / "index.html"
    source_file.parent.mkdir(parents=True)
    built_index.parent.mkdir(parents=True)
    source_file.write_text("source", encoding="utf-8")
    built_index.write_text("build", encoding="utf-8")

    os.utime(built_index, (100, 100))
    os.utime(source_file, (200, 200))

    assert _showcase_build_required(showcase_dir) is True


def test_showcase_build_not_required_when_build_is_current(tmp_path):
    showcase_dir = tmp_path / "showcase_ui"
    source_file = showcase_dir / "src" / "app" / "agent.service.ts"
    built_index = showcase_dir / "dist" / "frontend" / "browser" / "index.html"
    source_file.parent.mkdir(parents=True)
    built_index.parent.mkdir(parents=True)
    source_file.write_text("source", encoding="utf-8")
    built_index.write_text("build", encoding="utf-8")

    os.utime(source_file, (100, 100))
    os.utime(built_index, (200, 200))

    assert _showcase_build_required(showcase_dir) is False


def _showcase_with_manifests(tmp_path, *, stamp_mtime=None):
    showcase_dir = tmp_path / "showcase_ui"
    showcase_dir.mkdir()
    for name in ("package.json", "package-lock.json"):
        path = showcase_dir / name
        path.write_text("{}", encoding="utf-8")
        os.utime(path, (100, 100))
    if stamp_mtime is not None:
        stamp = showcase_dir / "node_modules" / ".package-lock.json"
        stamp.parent.mkdir()
        stamp.write_text("{}", encoding="utf-8")
        os.utime(stamp, (stamp_mtime, stamp_mtime))
    return showcase_dir


def test_npm_install_required_when_node_modules_missing(tmp_path):
    assert _npm_install_required(_showcase_with_manifests(tmp_path)) is True


def test_npm_install_not_required_when_lock_stamp_is_current(tmp_path):
    assert _npm_install_required(_showcase_with_manifests(tmp_path, stamp_mtime=200)) is False


def test_npm_install_required_when_package_lock_is_newer(tmp_path):
    showcase_dir = _showcase_with_manifests(tmp_path, stamp_mtime=200)
    os.utime(showcase_dir / "package-lock.json", (300, 300))

    assert _npm_install_required(showcase_dir) is True


def _recording_console():
    return Console(file=io.StringIO(), force_terminal=False, width=120)


def test_ensure_showcase_built_skips_install_when_deps_current(monkeypatch):
    steps = []
    monkeypatch.setattr(ui, "_showcase_build_required", lambda showcase_dir: True)
    monkeypatch.setattr(ui, "_npm_install_required", lambda showcase_dir: False)
    monkeypatch.setattr(ui, "_resolve_npm_executable", lambda: "npm")
    monkeypatch.setattr(
        ui, "_run_build_step", lambda console, label, cmd, cwd: steps.append((label, cmd))
    )
    console = _recording_console()

    ensure_showcase_built(console)

    assert [label for label, _ in steps] == ["② ng build"]
    assert steps[0][1] == ["npm", "run", "build"]
    assert "Showcase UI built in" in console.file.getvalue()


def test_ensure_showcase_built_runs_install_first_when_deps_changed(monkeypatch):
    steps = []
    monkeypatch.setattr(ui, "_showcase_build_required", lambda showcase_dir: True)
    monkeypatch.setattr(ui, "_npm_install_required", lambda showcase_dir: True)
    monkeypatch.setattr(ui, "_resolve_npm_executable", lambda: "npm")
    monkeypatch.setattr(
        ui, "_run_build_step", lambda console, label, cmd, cwd: steps.append((label, cmd))
    )

    ensure_showcase_built(_recording_console())

    assert [label for label, _ in steps] == ["① npm install (dependencies changed)", "② ng build"]
    assert steps[0][1] == ["npm", "install", "--no-audit", "--no-fund", "--loglevel=warn"]


def test_ensure_showcase_built_reports_failure_with_manual_command(monkeypatch):
    monkeypatch.setattr(ui, "_showcase_build_required", lambda showcase_dir: True)
    monkeypatch.setattr(ui, "_npm_install_required", lambda showcase_dir: False)
    monkeypatch.setattr(ui, "_resolve_npm_executable", lambda: "npm")

    def failing_step(console, label, cmd, cwd):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(ui, "_run_build_step", failing_step)
    console = _recording_console()

    ensure_showcase_built(console)  # must not raise: the server still starts

    output = console.file.getvalue()
    assert "Failed to auto-build Showcase UI" in output
    assert "npm install && npm run build" in output


def test_run_build_step_streams_child_output_and_raises_on_failure(tmp_path):
    console = _recording_console()
    cmd = [sys.executable, "-c", "print('hello from child'); import sys; sys.exit(3)"]

    with pytest.raises(subprocess.CalledProcessError) as excinfo:
        _run_build_step(console, "② ng build", cmd, tmp_path)

    assert excinfo.value.returncode == 3
    output = console.file.getvalue()
    assert "② ng build" in output
    assert "hello from child" in output


def test_run_build_step_strips_ansi_and_succeeds(tmp_path):
    console = _recording_console()
    cmd = [sys.executable, "-c", "print('\\x1b[32mdone\\x1b[0m')"]

    _run_build_step(console, "step", cmd, tmp_path)

    output = console.file.getvalue()
    assert "done" in output
    assert "\x1b[32m" not in output


@pytest.mark.parametrize("entry", ["restart_flag", "interactive_choice"])
@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("pids", [[], [7]])
def test_ui_restart_does_not_start_next_to_a_listener_it_could_not_stop(
    monkeypatch, capsys, tmp_path, entry, stopped, pids
):
    """Both restart paths exit 1 when stop_server fails, and start the server when it succeeds.

    The verdict is the success flag alone, whatever PIDs were stopped.
    """
    import typer

    from apps.admin_console import server as admin_server
    from artemis.config import paths
    from artemis.runtime import server_lifecycle

    started = []
    stop_calls = []
    failure = "Port 8888 is held by a process that is not an Artemis server (PID: 42)"

    def stop_server(**kwargs):
        stop_calls.append(kwargs["port"])
        return (True, "stopped", pids) if stopped else (False, failure, pids)

    monkeypatch.setattr(server_lifecycle, "stop_server", stop_server)
    monkeypatch.setattr(server_lifecycle, "is_port_in_use", lambda _port: True)
    monkeypatch.setattr(server_lifecycle, "find_server_pids", lambda _port: [42])
    monkeypatch.setattr(ui, "load_session_reconciler", lambda: None)
    built = []
    monkeypatch.setattr(ui, "ensure_showcase_built", lambda _console: built.append(True))
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(ui, "warn_if_console_script_shim", lambda _console: None)
    monkeypatch.setattr(paths, "get_env_file", lambda: tmp_path / ".env")
    monkeypatch.setattr(admin_server, "run_ui_server", lambda **kwargs: started.append(kwargs))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "2")

    def launch():
        ui.ui_command(port=8888, open_browser=False, restart=entry == "restart_flag")

    if stopped:
        launch()
        assert [call["port"] for call in started] == [8888]
        assert stop_calls == [8888]
        assert built == [True]
    else:
        with pytest.raises(typer.Exit) as exited:
            launch()
        assert exited.value.exit_code == 1
        assert started == []
        assert stop_calls == [8888]
        assert built == []  # nothing is prepared for a server that will not start
        assert failure in capsys.readouterr().out
