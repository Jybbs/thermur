"""
Checks the download paths and the cold and offline runs of the warm
workflow.
"""

from collections.abc  import Callable
from common.stand_ins import StandIn
from os               import environ
from pathlib          import Path
from pytest           import Config, fixture, mark
from subprocess       import run
from yaml             import safe_load


@fixture
def provision(pytestconfig: Config) -> list[dict]:
    """
    Reads the steps that install the tools and restore the archives.
    """
    action = pytestconfig.rootpath / ".github/actions/provision/action.yml"
    return safe_load(action.read_text())["runs"]["steps"]


@fixture
def verification(pytestconfig: Config) -> dict:
    """
    Reads the job a development branch can run manually.
    """
    workflow = pytestconfig.rootpath / ".github/workflows/warm.yml"
    return safe_load(workflow.read_text())["jobs"]["verify"]


def test_each_suite_runs_cold_and_restores_on_a_separate_runner(
    provision    : list[dict],
    verification : dict
):
    """
    Verifies that only the restored rows request archives, that both
    archives are required where used, and that no row writes a cache.
    """
    rows = verification["strategy"]["matrix"]["include"]
    assert {(row["task"], row["mode"]) for row in rows} == {
        (
            task, mode
        ) for task in ("py:test", "site:test") for mode in ("cold", "restore")
    }
    setup, cold, package, site, _ = verification["steps"]
    assert setup["uses"] == "$/.github/actions/provision"
    assert setup["with"] == {
        "jax"    : "${{ matrix.task == 'py:test' }}",
        "tools"  : "${{ matrix.tools }}",
        "verify" : "${{ matrix.mode }}"
    }
    assert "matrix.mode == 'cold'" in cold["if"]
    assert all("matrix.mode == 'restore'" in step["if"] for step in (package, site))
    assert "--offline" in site["run"]
    restores = {step["id"]: step for step in provision if "cache/restore@" in step.get(
        "uses",
        ""
    )}
    assert all(
        "inputs.verify != 'cold'" in restores[key]["if"] for key in ("packages", "jax")
    )
    assert "inputs.verify == 'restore'" in restores["jax"]["with"]["fail-on-cache-miss"]
    assert any(
        "inputs.verify == 'restore'" in step.get("if", "")
        and "steps.packages.outputs.cache-hit != 'true'" in step["if"]
        and "exit 1" in step["run"] for step in provision
    )


def test_only_download_directories_enter_the_uv_archive(
    provision : list[dict],
    stand_in  : Callable[[str, str], StandIn],
    tmp_path  : Path
):
    """
    Runs the path selection before the cache exists. Listing a parent
    directory would archive its environments even with an exclusion.
    """
    output = tmp_path / "output"
    cache  = tmp_path / "uv"
    stand_in("mise", 'echo "$CACHE"')
    stand_in("jq", "echo runtime")
    downloads = next(step for step in provision if step.get("id") == "downloads")
    run(
        ["bash", "-e", "-c", downloads["run"]],
        check = True,
        cwd   = tmp_path,
        env   = dict(
            environ,
            CACHE         = str(cache),
            GITHUB_OUTPUT = str(output),
            SITE          = "false",
            UV_LOCK       = "lock",
            VERIFY        = ""
        )
    )
    paths = output.read_text().split("paths<<END\n")[1].split("\nEND")[0]
    assert set(paths.splitlines()) == {
        f"{cache}/{kind}-v*" for kind in ("archive", "wheels", "sdists", "simple")
    }
    assert [
        step["with"]["path"] for step in provision
        if "steps.packages.outputs.cache-primary-key" in (
            step.get("with", {})
                .get("key", "")
        )
        or step.get("id") == "packages"
    ] == ["${{ steps.downloads.outputs.paths }}"] * 2


@mark.parametrize(("read", "status"), [("restored", 0), ("new", 1)])
def test_offline_verification_requires_a_read_of_a_restored_compilation(
    lock_copy    : Path,
    read         : str,
    stand_in     : Callable[[str, str], StandIn],
    status       : int,
    verification : dict
):
    """
    A new kernel gets its own access stamp. Only a new access stamp on a
    previously restored kernel proves reuse.
    """
    cache = lock_copy / ".cache/jax"
    cache.mkdir(parents=True)
    (cache / "restored-cache").write_bytes(b"compiled")
    tool = stand_in(
        "mise",
        'if [ "$1" = run ]; then\n'
        "  echo compiled > .cache/jax/new-cache\n"
        f"  touch -t 209901010000 .cache/jax/{read}-atime\nfi"
    )
    package = next(
        step for step in verification["steps"] if "uv sync" in step.get("run", "")
    )
    result = run(
        ["bash", "-e", "-c", package["run"]],
        cwd = lock_copy,
        env = dict(environ, RUNNER_TEMP=str(lock_copy))
    )

    assert result.returncode == status
    assert tool.commands == [
        "mise x -- uv sync --locked --offline",
        f"mise run --force --report-file {lock_copy / 'report.json'} py:test"
    ]
