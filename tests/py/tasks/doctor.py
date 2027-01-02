"""
Pins the `[doctor.checks.tools]` check in `.mise/config.toml` through the
real `mise doctor project --json`, asserting that it fails when a tool the
project pins is missing and passes when only a global configuration pins an
uninstalled tool.
"""

from json       import loads
from os         import environ
from pathlib    import Path
from pytest     import Config, MonkeyPatch
from subprocess import run
from tomllib    import loads as from_toml


def doctor_tools(root: Path) -> dict:
    """
    Runs `mise doctor project --json` in `root` and returns the entry for
    the `tools` check.
    """
    result = run(
        ["mise", "doctor", "project", "--json"],
        capture_output = True,
        cwd            = root,
        text           = True
    )
    report = loads(result.stdout)
    checks = report.get("checks", report) if isinstance(report, dict) else report
    return next(check for check in checks if check["name"] == "tools")


def test_doctor_fails_when_a_project_pinned_tool_is_missing(
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    tmp_path     : Path
):
    """
    Asserts that `mise doctor project` fails its `tools` check when a tool
    pinned in `.mise/config.toml` is not installed in the active mise data
    directory.
    """
    mise_dir = tmp_path / ".mise"
    mise_dir.mkdir()
    (mise_dir / "config.toml").write_text(
        (pytestconfig.rootpath / ".mise/config.toml").read_text(encoding="utf-8"),
        encoding = "utf-8"
    )
    (mise_dir / "mise.lock").write_text(
        (pytestconfig.rootpath / ".mise/mise.lock").read_text(encoding="utf-8"),
        encoding = "utf-8"
    )
    monkeypatch.setenv("MISE_DATA_DIR", str(tmp_path / "mise-data"))
    monkeypatch.setenv("MISE_TRUSTED_CONFIG_PATHS", str(tmp_path))

    assert doctor_tools(tmp_path)["status"] == "fail"


def test_doctor_ignores_missing_tools_from_global_configuration(
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    tmp_path     : Path
):
    """
    Asserts that `mise doctor project` passes its `tools` check when every
    project-pinned tool is installed, even while the user's global mise
    configuration pins a tool that is not installed.
    """
    config = from_toml(
        (pytestconfig.rootpath / ".mise/config.toml").read_text(encoding="utf-8")
    )
    tools_check = config["doctor"]["checks"]["tools"]
    ripgrep     = config["tools"]["ripgrep"]
    project     = tmp_path / "project"
    (project / ".mise").mkdir(parents=True)
    (project / ".mise/config.toml").write_text(
        "[doctor.checks.tools]\n"
        f'description = {tools_check["description"]!r}\n'
        f'hint        = {tools_check["hint"]!r}\n'
        f"run         = '''{tools_check['run']}'''\n"
        "\n[settings]\nauto_install = false\n"
        f'\n[tools]\nripgrep = "{ripgrep}"\n',
        encoding = "utf-8"
    )
    data_dir = tmp_path / "mise-data"
    (data_dir / "installs/ripgrep" / ripgrep).mkdir(parents=True)
    global_config = Path(environ["HOME"]) / ".config/mise/config.toml"
    global_config.parent.mkdir(exist_ok=True, parents=True)
    global_config.write_text('[tools]\nlychee = "0.24.2"\n', encoding="utf-8")
    monkeypatch.setenv("MISE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MISE_GLOBAL_CONFIG_FILE", str(global_config))
    monkeypatch.setenv(
        "MISE_TRUSTED_CONFIG_PATHS",
        f"{project}:{global_config.parent}"
    )

    installed = run(
        ["mise", "ls", "--project", "--no-header"],
        capture_output = True,
        check          = True,
        cwd            = project,
        text           = True
    )
    assert "ripgrep" in installed.stdout
    assert "(missing)" not in installed.stdout
    assert doctor_tools(project)["status"] == "pass"
