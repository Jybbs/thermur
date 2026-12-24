"""
Pins the arguments each `site` task hands the tool it runs, meaning the copy
under `docs/node_modules/.bin` each runs, every argument a reader adds, the
annotations the lint and the cruft report print under GitHub Actions, and
the environment every `bun` command in the clone runs under.
"""

from collections.abc  import Callable
from common.stand_ins import StandIn
from common.tasks     import run_site
from pathlib          import Path
from pytest           import Config, MonkeyPatch, mark, param
from subprocess       import run


@mark.parametrize(
    ("task", "actions", "passed"),
    [
        param(
            "cruft",
            "true",
            [
                "knip", "--reporter", "github-actions", "--marker", "knip",
                "--cycles", "--reporter", "github-actions", "--marker"
            ],
            id = "cruft-actions"
        ),
        param(
            "cruft",
            "",
            [
                "knip", "--reporter", "symbols", "--marker", "knip",
                "--cycles", "--reporter", "symbols", "--marker"
            ],
            id = "cruft-empty"
        ),
        param("press", None, ["vitepress", "build", "--marker"], id="press"),
        param("serve", None, ["vitepress", "dev", "--marker"], id="serve"),
        param(
            "test",
            None,
            [
                "vitest", "run", "--config",
                ".vitepress/config/vitest.config.ts", "--passWithNoTests", "--marker",
                "vitest", "run", "--config",
                "../tests/scripts/vitest.config.ts", "--passWithNoTests", "--marker"
            ],
            id = "test"
        ),
        param(
            "affected",
            None,
            [
                "vitest", "run", "--changed", "main",
                "--config", ".vitepress/config/vitest.config.ts", "--passWithNoTests",
                "--marker", "vitest", "run",
                "--changed", "main", "--config",
                "../tests/scripts/vitest.config.ts", "--passWithNoTests", "--marker"
            ],
            id = "affected"
        ),
        param(
            "coverage",
            None,
            [
                "vitest", "run", "--config", ".vitepress/config/vitest.config.ts",
                "--coverage", "--passWithNoTests", "--marker",
                "vitest", "run", "--config",
                "../tests/scripts/vitest.config.ts", "--passWithNoTests", "--marker"
            ],
            id = "coverage"
        ),
        param(
            "typecheck",
            None,
            [
                "tsc", "--project", ".vitepress/tsconfig.json", "--marker",
                "tsc", "--project", "../tests/scripts/tsconfig.json", "--marker"
            ],
            id = "typecheck"
        )
    ]
)
def test_each_task_runs_its_tool_from_the_site_s_own_packages(
    actions      : str | None,
    monkeypatch  : MonkeyPatch,
    passed       : list[str],
    pytestconfig : Config,
    site         : Path,
    task         : str
):
    """
    Asserts that each `site` task runs the copy of its tool under
    `docs/node_modules/.bin` on the arguments it fixes followed by every
    argument a reader adds, the cruft report running knip a second time
    over import cycles alone and taking the GitHub Actions reporter where
    `GITHUB_ACTIONS` is set.
    """
    if actions is not None:
        monkeypatch.setenv("GITHUB_ACTIONS", actions)

    assert run_site(site, pytestconfig, task).stdout.splitlines() == passed


@mark.parametrize("task", ["affected", "coverage", "test"])
def test_a_filter_matching_neither_suite_fails_the_task(
    pytestconfig : Config,
    site         : Path,
    task         : str
):
    """
    Asserts that a `site` task running both suites exits with status `1`,
    running neither, where Vitest lists no test file of either for the
    arguments a reader adds.
    """
    (site / "node_modules/.bin/vitest").write_text("#!/bin/sh\n")

    ran = run_site(site, pytestconfig, task)

    assert (ran.returncode, ran.stdout) == (1, "")
    assert "No test file in either suite matches: --marker" in ran.stderr


@mark.parametrize(
    "listed",
    [".vitepress/config/vitest.config.ts", "../tests/scripts/vitest.config.ts"],
    ids = ["site", "scripts"]
)
def test_a_filter_matching_one_suite_runs_the_task(
    listed       : str,
    pytestconfig : Config,
    site         : Path
):
    """
    Asserts that `site:test` passes where Vitest lists a test file of only
    one suite for the arguments a reader adds.
    """
    (site / "node_modules/.bin/vitest").write_text(
        '#!/bin/sh\n[ "$1" = list ] || exit 0\n'
        f'case "$*" in *"{listed}"*) echo listed ;; esac\n'
    )

    assert run_site(site, pytestconfig, "test").returncode == 0


@mark.parametrize("task", ["coverage", "test"])
def test_a_run_on_changed_files_passes_where_no_test_is_listed(
    pytestconfig : Config,
    site         : Path,
    task         : str
):
    """
    Asserts that a `site` task given `--changed` runs both suites where
    Vitest lists no test file of either, as for a change that reaches no
    test.
    """
    (site / "node_modules/.bin/vitest").write_text(
        '#!/bin/sh\n[ "$1" = list ] || echo "$1"\n'
    )

    ran = run(
        [pytestconfig.rootpath / ".mise/tasks/site" / task, "--changed", "main"],
        capture_output = True,
        cwd            = site,
        text           = True
    )

    assert (ran.returncode, ran.stdout.splitlines()) == (0, ["run", "run"])


@mark.parametrize(
    ("actions", "format"),
    [param("true", "github", id="actions"), param(None, "default", id="unset")]
)
def test_the_lint_runs_oxlint_from_the_root_over_the_site_and_its_suites(
    actions      : str | None,
    format       : str,
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    site         : Path,
    stand_in     : Callable[[str, str], StandIn]
):
    """
    Asserts that the lint runs the copy of Oxlint under
    `docs/node_modules/.bin` from the root, since Oxlint takes no path
    holding `..`, over the site, the kit, the release script's record, and
    their suites under `tests/`, printing annotations where `GITHUB_ACTIONS`
    is set.
    """
    if actions is not None:
        monkeypatch.setenv("GITHUB_ACTIONS", actions)

    hook = stand_in("hk", "exit 0")
    assert not hook.commands
    assert run_site(site.parent, pytestconfig, "lint").stdout.splitlines() == [
        "oxlint", "--config", "docs/.vitepress/config/.oxlintrc.json", "--format",
        format, "--ignore-pattern", ".github/scripts/gh.ts", "--ignore-pattern",
        ".github/scripts/release.ts", "--marker", "docs/.vitepress", "docs/kit",
        ".github/scripts", "tests/kit", "tests/scripts", "tests/site"
    ]
    assert hook.commands == ["hk check --all --step oxfmt"]


@mark.parametrize("shared", [True, False])
def test_worktrees_keep_the_default_package_caches_and_installations(
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    shared       : bool,
    tmp_path     : Path
):
    """
    Asserts that the environment mise sets for every command in the clone,
    a `bun` typed by hand included, skips each package's install scripts and
    leaves the download caches, link mode and environment at their defaults
    even when the project has a shared store.
    """
    root = tmp_path / "worktrees/branch"
    (root / ".mise").mkdir(parents=True)
    (root / "docs").mkdir()
    (pytestconfig.rootpath / ".mise/config.toml").copy(root / ".mise/config.toml")
    monkeypatch.setenv("MISE_TRUSTED_CONFIG_PATHS", str(root))
    if shared:
        (tmp_path / ".store").mkdir()
    for name in (
        "BUN_INSTALL_CACHE_DIR", "NPM_CONFIG_IGNORE_SCRIPTS", "UV_CACHE_DIR",
        "UV_LINK_MODE", "UV_PROJECT_ENVIRONMENT"
    ):
        monkeypatch.delenv(name, raising=False)
    printed = run(
        [
            "mise",
            "x",
            "--",
            "sh",
            "-c",
            'printf "%s\\n" "$NPM_CONFIG_IGNORE_SCRIPTS" "$BUN_INSTALL_CACHE_DIR" '
            '"$UV_CACHE_DIR" "$UV_LINK_MODE" "$UV_PROJECT_ENVIRONMENT"'
        ],
        capture_output = True,
        check          = True,
        cwd            = root / "docs",
        text           = True
    )

    assert printed.stdout.splitlines() == ["true", "", "", "", ""]
