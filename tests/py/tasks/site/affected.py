"""
Pins that `site:affected` runs the whole suite where a file other than
Python was deleted since the merge base with the upstream of `main`.
"""

from common.edits import git, upstream
from common.tasks import run_site
from pathlib      import Path
from pytest       import Config, mark, param

from thermur.repo.checkout import Checkout


@mark.parametrize(
    ("deleted", "moved", "passed"),
    [
        param(
            "docs/pages/index.md",
            None,
            [
                "vitest", "run", "--config",
                ".vitepress/config/vitest.config.ts", "--passWithNoTests", "--marker",
                "vitest", "run", "--config",
                "../tests/scripts/vitest.config.ts", "--passWithNoTests", "--marker"
            ],
            id = "page"
        ),
        param(
            "docs/pages/index.md",
            "docs/pages/home.md",
            [
                "vitest", "run", "--config",
                ".vitepress/config/vitest.config.ts", "--passWithNoTests", "--marker",
                "vitest", "run", "--config",
                "../tests/scripts/vitest.config.ts", "--passWithNoTests", "--marker"
            ],
            id = "renamed"
        ),
        param(
            "src/flock.py",
            None,
            [
                "vitest", "run", "--changed", "main",
                "--config", ".vitepress/config/vitest.config.ts",
                "--passWithNoTests", "--marker",
                "vitest", "run", "--changed", "main",
                "--config", "../tests/scripts/vitest.config.ts",
                "--passWithNoTests", "--marker"
            ],
            id = "python"
        )
    ]
)
def test_the_affected_site_tests_run_whole_where_a_file_other_than_python_was_deleted(
    deleted      : str,
    moved        : str | None,
    passed       : list[str],
    pytestconfig : Config,
    site         : Path
):
    """
    Asserts that `site:affected` runs the whole suite where a file other
    than Python was deleted since the merge base with the upstream of
    `main`, wherever it sat, a file git renames included, since Vitest
    selects no test for a deleted file that only a glob declared, and keeps
    `--changed main` where only Python was deleted.
    """
    if moved is None:
        (site.parent / deleted).unlink()
    else:
        git(Checkout(root=site.parent), "mv", deleted, moved)

    assert run_site(site, pytestconfig, "affected").stdout.splitlines() == passed


def test_a_failed_site_test_is_never_retried(pytestconfig: Config, site: Path):
    """
    A passing full run must never replace the failure of a selected test.
    """
    vitest = site / "node_modules/.bin/vitest"
    vitest.write_text('#!/bin/sh\necho "$*"\n[ "$2" != --changed ]\n')

    result = run_site(site, pytestconfig, "affected")

    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        "run --changed main --config .vitepress/config/vitest.config.ts "
        "--passWithNoTests --marker"
    ]


def test_the_affected_site_tests_diff_from_the_upstream_of_main(
    pytestconfig : Config,
    site         : Path
):
    """
    Asserts that `site:affected` takes Vitest's `--changed` from the
    upstream of `main` and runs no whole suite for a page deleted there that
    the branch merged and the local `main`, which only a pull moves, still
    holds.
    """
    repository = Checkout(root=site.parent)
    git(repository, "switch", "--create", "change", "--quiet")
    git(repository, "switch", "--quiet", "main")
    git(repository, "rm", "--quiet", "docs/pages/index.md")
    git(repository, "commit", "--message=Delete", "--quiet")
    upstream(repository)
    git(repository, "switch", "--quiet", "change")
    git(repository, "merge", "--no-edit", "--quiet", "main")
    git(repository, "update-ref", "refs/heads/main", "main~")

    assert run_site(site, pytestconfig, "affected").stdout.splitlines() == [
        "vitest", "run", "--changed", "origin/main",
        "--config", ".vitepress/config/vitest.config.ts",
        "--passWithNoTests", "--marker",
        "vitest", "run", "--changed", "origin/main",
        "--config", "../tests/scripts/vitest.config.ts",
        "--passWithNoTests", "--marker"
    ]


def test_the_site_runs_whole_where_main_is_missing(pytestconfig: Config, site: Path):
    """
    Asserts that a checkout without main still runs the whole site suite.
    """
    git(Checkout(root=site.parent), "branch", "--move", "main", "trunk")

    result = run_site(site, pytestconfig, "affected")

    assert result.returncode == 0
    assert result.stdout.splitlines() == [
        "vitest", "run", "--config",
        ".vitepress/config/vitest.config.ts", "--passWithNoTests", "--marker",
        "vitest", "run", "--config",
        "../tests/scripts/vitest.config.ts", "--passWithNoTests", "--marker"
    ]
