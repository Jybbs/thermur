#!/usr/bin/env -S uv run --exact --locked
# MISE alias       = "bump"
# MISE description = "Move `[project].version` to the next release, or to the one named"
# USAGE arg "[version]" help="Move to exactly this release"
# USAGE flag "--major" help="Move to the next major release"
# USAGE flag "--patch" help="Move to the next patch release"
"""
Moves the `[project].version` that `pyproject.toml` declares to the next
minor release, the next patch or major one under `--patch` or `--major`, or
the release given, as the `repo:bump` task. `uv version --frozen` writes the
manifest without resolving the lockfile again, after the task has written
the release `--dry-run` prints into the `version` of `CITATION.cff` and the
`thermur` entry of `uv.lock`, so a citation naming another release fails the
bump before any file moves, and every other pin stays where it stands. mise
passes each flag the usage spec above declares through a `usage_` variable.
"""

from os                import environ
from packaging.version import Version
from re                import fullmatch
from sys               import stderr

from thermur.repo.checkout import Checkout
from thermur.repo.schemas  import Edit


def main():
    """
    Moves the version and prints the one it moved to, exiting with status
    `2` where more than one of a version, `--patch`, and `--major` is given,
    or where the version given is not an `X.Y.Z` release above the current
    one.
    """
    named = [
        part for part in ("major", "patch") if environ.get(f"usage_{part}") == "true"
    ]
    exact = environ.get("usage_version")
    if len(named) + bool(exact) > 1:
        print(
            "A version, `--patch`, and `--major` each name a release, so give one",
            file = stderr
        )
        raise SystemExit(2)

    checkout = Checkout()
    current  = checkout.manifest.version
    if exact and (
        not fullmatch(r"(0|[1-9]\d*)(\.(0|[1-9]\d*)){2}", exact)
        or Version(exact) <= Version(current)
    ):
        print(f"`{exact}` is no `X.Y.Z` release above `{current}`", file=stderr)
        raise SystemExit(2)

    target  = (exact,) if exact else ("--bump", next(iter(named), "minor"))
    bump    = ("uv", "version", *target, "--frozen", "--short")
    version = checkout.run(*bump, "--dry-run", capture=True).stdout.strip()
    for ahead, file in [
        ("^version: ", checkout.citation.file),
        (r'^name = "thermur"\nversion = "', checkout.lock.file)
    ]:
        Edit(
            ahead   = ahead,
            current = current,
            file    = file,
            newest  = version
        ).write(checkout.root)

    checkout.run(*bump, capture=True)
    print(version)


if __name__ == "__main__":
    main()
