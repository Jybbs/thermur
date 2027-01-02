#!/usr/bin/env python3
# MISE description = "Choose the checks a pull request's changed files run"
"""
Chooses which checks of `🐦‍⬛ CI` a run takes, the package's, the site's, or
both, from the files its pull request changes, as the `gha:scope` task the
`🧭 Scope` job runs on the runner's own interpreter and the `gh` mise pins.
`Scope` holds the filter of each side.
"""

from contextlib  import nullcontext
from dataclasses import dataclass
from os          import environ
from pathlib     import PurePosixPath
from subprocess  import check_output
from typing      import ClassVar, Self


@dataclass(frozen=True)
class Scope:
    """
    The files one run's pull request changes, or `None` on a run no pull
    request started, which takes every check.
    """

    files: tuple[str, ...] | None

    filters: ClassVar[dict[str, tuple[str, ...]]] = {
        "package" : (
            "**", "!docs/.vitepress/**", "!tests/kit/**",
            "!tests/site/**", "docs/.vitepress/lib/measured/**",
            "docs/.vitepress/lib/rendered/**", "**/*.toml"
        ),
        "site"    : (
            ".github/CONTRIBUTING.md", ".github/PULL_REQUEST_TEMPLATE.md",
            ".github/README.md", ".github/actions/provision/**",
            ".github/labels.toml", ".github/scripts/**",
            ".github/workflows/ci.yml", ".gitignore",
            ".mise/config.toml", ".mise/lib/suites.sh",
            ".mise/mise.lock", ".mise/tasks/gha/scope.py",
            ".mise/tasks/repo/release", ".mise/tasks/site/**",
            "docs/**", "hk.pkl",
            "pyproject.toml", "src/thermur/identity/fonts/**",
            "tests/kit/**", "tests/scripts/**",
            "tests/site/**"
        )
    }
    """
    The globs of each side, read as GitHub reads a `paths` filter, so the last
    glob matching a file decides it and a `!` glob leaves the file out.
    """

    @classmethod
    def running(cls) -> Self:
        """
        Reads the files of the pull request `PULL` numbers, a renamed file
        under both its names, or none where `PULL` is unset or empty.
        """
        if not (number := environ.get("PULL")):
            return cls(None)

        listing = check_output(
            [
                "gh", "api", "--jq",
                ".[] | .filename, .previous_filename // empty", "--paginate",
                f"repos/{environ['GITHUB_REPOSITORY']}/pulls/{number}/files"
                "?per_page=100"
            ],
            text = True
        )
        return cls(tuple(listing.splitlines()))

    def runs(self, side: str) -> bool:
        """
        Tells whether the run takes the checks of `side`, which any one file
        its filter keeps calls for.
        """
        return self.files is None or any(
            next(
                (
                    not glob.startswith("!")
                    for glob in reversed(self.filters[side])
                    if PurePosixPath(file).full_match(glob.removeprefix("!"))
                ),
                False
            )
            for file in self.files
        )

    def write(self):
        """
        Appends `package` and `site`, each `true` or `false`, to
        `$GITHUB_OUTPUT` for the other jobs to read, or prints them where
        that variable is unset.
        """
        path = environ.get("GITHUB_OUTPUT")
        with open(path, "a", encoding="utf-8") if path else nullcontext() as page:
            for side in self.filters:
                print(f"{side}={str(self.runs(side)).lower()}", file=page)


if __name__ == "__main__":
    Scope.running().write()
