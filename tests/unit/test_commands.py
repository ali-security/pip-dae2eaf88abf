import contextlib
import datetime
import hashlib
import importlib.abc
import json
import logging
import sys
from importlib.machinery import ModuleSpec
from optparse import Values
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple
from unittest import mock

import pytest
from pip._vendor.packaging.version import Version

from pip._internal.cli.base_command import Command
from pip._internal.cli.req_command import (
    IndexGroupCommand,
    RequirementCommand,
    SessionCommandMixin,
)
from pip._internal.cli.status_codes import SUCCESS
from pip._internal.commands import commands_dict, create_command
from pip._internal.self_outdated_check import UpgradePrompt

# These are the expected names of the commands whose classes inherit from
# IndexGroupCommand.
EXPECTED_INDEX_GROUP_COMMANDS = ["download", "index", "install", "list", "wheel"]


def check_commands(pred: Callable[[Command], bool], expected: List[str]) -> None:
    """
    Check the commands satisfying a predicate.
    """
    commands = [create_command(name) for name in sorted(commands_dict)]
    actual = [command.name for command in commands if pred(command)]
    assert actual == expected, f"actual: {actual}"


def test_commands_dict__order() -> None:
    """
    Check the ordering of commands_dict.
    """
    names = list(commands_dict)
    # A spot-check is sufficient to check that commands_dict encodes an
    # ordering.
    assert names[0] == "install"
    assert names[-1] == "help"


@pytest.mark.parametrize("name", list(commands_dict))
def test_create_command(name: str) -> None:
    """Test creating an instance of each available command."""
    command = create_command(name)
    assert command.name == name
    assert command.summary == commands_dict[name].summary


def test_session_commands() -> None:
    """
    Test which commands inherit from SessionCommandMixin.
    """

    def is_session_command(command: Command) -> bool:
        return isinstance(command, SessionCommandMixin)

    expected = ["download", "index", "install", "list", "search", "uninstall", "wheel"]
    check_commands(is_session_command, expected)


def test_index_group_commands() -> None:
    """
    Test the commands inheriting from IndexGroupCommand.
    """

    def is_index_group_command(command: Command) -> bool:
        return isinstance(command, IndexGroupCommand)

    check_commands(is_index_group_command, EXPECTED_INDEX_GROUP_COMMANDS)

    # Also check that the commands inheriting from IndexGroupCommand are
    # exactly the commands with the --no-index option.
    def has_option_no_index(command: Command) -> bool:
        return command.parser.has_option("--no-index")

    check_commands(has_option_no_index, EXPECTED_INDEX_GROUP_COMMANDS)


@pytest.mark.parametrize("command_name", EXPECTED_INDEX_GROUP_COMMANDS)
@pytest.mark.parametrize(
    "disable_pip_version_check, no_index, expected_called",
    [
        # The fetch phase only runs when both disable_pip_version_check
        # and no_index are False.
        (False, False, True),
        (False, True, False),
        (True, False, False),
        (True, True, False),
    ],
)
@mock.patch("pip._internal.cli.req_command._pip_self_version_check_fetch")
def test_index_group_pip_version_check(
    mock_version_check: mock.Mock,
    command_name: str,
    disable_pip_version_check: bool,
    no_index: bool,
    expected_called: bool,
) -> None:
    """
    Test whether the pre-body fetch runs when ``pip_version_check()`` is
    entered, for each of the IndexGroupCommand classes.
    """
    command = create_command(command_name)
    options = command.parser.get_default_values()
    options.disable_pip_version_check = disable_pip_version_check
    options.no_index = no_index
    # Return None so the emit branch is a no-op.
    mock_version_check.return_value = None

    with command.pip_version_check(options, []):
        pass
    if expected_called:
        mock_version_check.assert_called_once()
    else:
        mock_version_check.assert_not_called()


@mock.patch("pip._internal.cli.req_command._pip_self_version_check_fetch")
def test_install_pip_version_check_skipped_when_pip_is_a_requirement(
    mock_version_check: mock.Mock,
) -> None:
    """``pip install pip`` must skip the self-version check: the running pip
    may be replaced before emit."""
    command = create_command("install")
    options = command.parser.get_default_values()
    options.disable_pip_version_check = False
    options.no_index = False

    with command.pip_version_check(options, ["pip"]):
        pass
    mock_version_check.assert_not_called()

    with command.pip_version_check(options, ["pip==25.0"]):
        pass
    mock_version_check.assert_not_called()

    with command.pip_version_check(options, ["some-other-pkg"]):
        pass
    mock_version_check.assert_called_once()


def test_requirement_commands() -> None:
    """
    Test which commands inherit from RequirementCommand.
    """

    def is_requirement_command(command: Command) -> bool:
        return isinstance(command, RequirementCommand)

    check_commands(is_requirement_command, ["download", "install", "wheel"])


def _make_version_checking_command(
    command_name: str, cache_dir: Path
) -> Tuple[Command, Values]:
    command = create_command(command_name)
    options = command.parser.get_default_values()
    options.disable_pip_version_check = False
    options.no_index = False
    options.cache_dir = str(cache_dir)
    return command, options


@pytest.mark.parametrize("body_raises", [False, True])
def test_index_group_pip_version_check_fetches_before_body_and_emits_after(
    body_raises: bool, tmp_path: Path
) -> None:
    """
    The self version check must gather everything it needs before the
    command body runs, and only emit the notice once the body has finished
    (even when the body fails).
    """
    events: List[str] = []
    prompt = UpgradePrompt(old="1.0", new="2.0")

    def fake_fetch(session: object, options: Values) -> UpgradePrompt:
        events.append("fetch")
        return prompt

    def fake_emit(upgrade_prompt: Optional[UpgradePrompt]) -> None:
        events.append(f"emit {upgrade_prompt}")

    command, options = _make_version_checking_command("install", tmp_path)
    with mock.patch(
        "pip._internal.cli.req_command._pip_self_version_check_fetch",
        side_effect=fake_fetch,
    ), mock.patch(
        "pip._internal.cli.req_command._pip_self_version_check_emit",
        side_effect=fake_emit,
    ):
        if body_raises:
            with pytest.raises(RuntimeError):
                with command.pip_version_check(options, []):
                    events.append("body")
                    raise RuntimeError("body failed")
        else:
            with command.pip_version_check(options, []):
                events.append("body")

    assert events == ["fetch", "body", f"emit {prompt}"]


@mock.patch("pip._internal.cli.req_command._pip_self_version_check_emit")
def test_index_group_pip_version_check_emits_nothing_when_fetch_fails(
    mock_emit: mock.Mock, tmp_path: Path
) -> None:
    """
    When the pre-body fetch fails, the error is swallowed and there is no
    upgrade prompt to show after the command body ran.
    """
    command, options = _make_version_checking_command("install", tmp_path)
    with mock.patch(
        "pip._internal.cli.req_command._pip_self_version_check_fetch",
        side_effect=RuntimeError("no network"),
    ):
        with command.pip_version_check(options, []):
            pass
    mock_emit.assert_called_once_with(None)


# The metadata backend is imported lazily, on the first inspection of the
# environment. The self version check needs it to look up the installed pip.
_METADATA_BACKEND_MODULES = (
    "pip._internal.metadata.importlib",
    "pip._internal.metadata.pkg_resources",
)


class _PipImportRecorder(importlib.abc.MetaPathFinder):
    """Record the pip modules loaded from disk around a command body.

    The body of ``pip install`` may overwrite pip's own files with the content
    of the installed wheels. Any pip module imported from then on would run
    that (possibly malicious) code.
    """

    def __init__(self) -> None:
        self.events: List[str] = []
        self.body_started = False

    def find_spec(
        self,
        fullname: str,
        path: Optional[Sequence[str]],
        target: Optional[ModuleType] = None,
    ) -> Optional[ModuleSpec]:
        if self.body_started:
            if fullname == "pip" or fullname.startswith("pip."):
                self.events.append(f"import after body: {fullname}")
        elif fullname in _METADATA_BACKEND_MODULES:
            self.events.append("load metadata backend")
        # Let the regular finders load the genuine module.
        return None


@contextlib.contextmanager
def _metadata_backend_not_loaded_yet() -> Iterator[_PipImportRecorder]:
    """Simulate a pip process which has not imported the metadata backend yet,
    and record the pip modules imported from then on."""
    import pip._internal.metadata
    from pip._internal.metadata import select_backend

    missing = object()
    saved: List[Tuple[Any, str]] = []
    for name in _METADATA_BACKEND_MODULES:
        saved.append((sys.modules, name))
        saved.append((pip._internal.metadata.__dict__, name.rpartition(".")[2]))
    saved_values = [namespace.pop(key, missing) for namespace, key in saved]
    select_backend.cache_clear()
    recorder = _PipImportRecorder()
    sys.meta_path.insert(0, recorder)
    try:
        yield recorder
    finally:
        sys.meta_path.remove(recorder)
        for (namespace, key), value in zip(saved, saved_values):
            namespace.pop(key, None)
            if value is not missing:
                namespace[key] = value
        select_backend.cache_clear()


def _seed_fresh_self_check_state(cache_dir: Path, pypi_version: str) -> None:
    """Write a recent selfcheck state file so no network access is needed."""
    selfcheck_dir = cache_dir / "selfcheck"
    selfcheck_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "key": sys.prefix,
        "last_check": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pypi_version": pypi_version,
    }
    statefile_name = hashlib.sha224(sys.prefix.encode()).hexdigest()
    (selfcheck_dir / statefile_name).write_text(json.dumps(state), encoding="utf-8")


def _run_install_main(
    command: Command,
    body: Callable[[], None],
    cache_dir: Path,
    args: Sequence[str],
    monkeypatch: pytest.MonkeyPatch,
) -> int:
    """Run ``pip install`` through ``Command.main()``, with the pip self
    version check enabled and ``body`` as the command body."""
    # The test suite disables the pip self version check by default.
    monkeypatch.setenv("PIP_DISABLE_PIP_VERSION_CHECK", "no")
    # Keep Command.main() from attaching logging handlers to pytest's
    # (short-lived) capture streams, which would leak into later tests.
    monkeypatch.setattr(
        "pip._internal.cli.base_command.setup_logging",
        lambda **kwargs: logging.INFO,
    )

    def run(options: Values, args: List[str]) -> int:
        body()
        return SUCCESS

    monkeypatch.setattr(command, "run", run)
    return command.main(["--cache-dir", str(cache_dir), *args])


@pytest.mark.parametrize(
    "args, check_runs",
    [
        ([], True),
        (["some-other-pkg"], True),
        (["pip"], False),
        (["pip==999.0"], False),
    ],
)
@pytest.mark.parametrize("pypi_version", ["1.0", "999.0"])
def test_install_self_version_check_loads_no_pip_code_after_body(
    pypi_version: str,
    args: List[str],
    check_runs: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    CVE-2026-6357: a wheel installed by ``pip install`` can overwrite pip's own
    modules. The pip self version check must load the pip code it needs before
    the command body runs, so the overwritten copy is never executed.
    """
    _seed_fresh_self_check_state(tmp_path, pypi_version)
    command = create_command("install")
    with _metadata_backend_not_loaded_yet() as recorder:

        def body() -> None:
            # Installing wheels may overwrite pip's own modules from here on.
            recorder.events.append("body")
            recorder.body_started = True

        status = _run_install_main(command, body, tmp_path, args, monkeypatch)

    assert status == SUCCESS
    # No pip module was loaded from disk once the command body started.
    assert recorder.events[-1] == "body"
    # The pip code the check needs was loaded before the command body ran,
    # unless the check was skipped altogether.
    assert ("load metadata backend" in recorder.events) is check_runs


def test_install_self_version_check_failed_fetch_loads_no_pip_code_after_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    CVE-2026-6357: if the pre-body part of the self version check fails, no
    part of it may be retried once the command body ran.
    """
    _seed_fresh_self_check_state(tmp_path, "999.0")
    command = create_command("install")

    def broken_build_session(*args: object, **kwargs: object) -> None:
        raise RuntimeError("cannot build session")

    monkeypatch.setattr(command, "_build_session", broken_build_session)
    with _metadata_backend_not_loaded_yet() as recorder:

        def body() -> None:
            recorder.events.append("body")
            recorder.body_started = True

        status = _run_install_main(command, body, tmp_path, [], monkeypatch)

    assert status == SUCCESS
    assert recorder.events == ["body"]


@mock.patch("pip._internal.self_outdated_check._get_current_remote_pip_version")
@mock.patch("pip._internal.self_outdated_check.get_default_environment")
def test_install_self_version_check_reads_environment_before_body(
    mock_get_env: mock.Mock,
    mock_get_remote: mock.Mock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    CVE-2026-6357: the installed pip distribution (version and installer) is
    inspected before the command body runs, never afterwards, when the
    environment may already have been rewritten by installed wheels.
    """
    events: List[str] = []

    def get_default_environment() -> mock.Mock:
        events.append("read environment")
        installed_dist = mock.Mock()
        installed_dist.version = Version("1.0")
        installed_dist.installer = "pip"
        return mock.Mock(get_distribution=mock.Mock(return_value=installed_dist))

    mock_get_env.side_effect = get_default_environment
    mock_get_remote.side_effect = lambda session, options: "2.0"

    command = create_command("install")
    with mock.patch(
        "pip._internal.cli.req_command._pip_self_version_check_emit",
        side_effect=lambda prompt: events.append(f"emit {prompt}"),
    ):
        status = _run_install_main(
            command, lambda: events.append("body"), tmp_path, [], monkeypatch
        )

    assert status == SUCCESS
    assert events == [
        "read environment",
        "body",
        f"emit {UpgradePrompt(old='1.0', new='2.0')}",
    ]
