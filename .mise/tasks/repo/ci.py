#!/usr/bin/env -S uv run --exact --locked
# MISE alias       = "ci"
# MISE description = "Run each row's task once `mise doctor project` passes"
"""
Runs `mise doctor project` and then every task the rows of the pull-request
workflows under `.github/workflows/` run, as the `repo:ci` task, so a
laptop runs what each row runs on a pull request, leaving out `py:combine`,
which reads the data of each domain's row, since `py:coverage` with
no argument enforces `fail_under` over the whole suite. The tasks run
under `--force`, because the run establishes a verdict, and a task whose
`sources` look current would otherwise pass without running. They run under
`--continue-on-error` as well, so mise waits for every task to finish and
report before it exits, rather than stopping the rest at the first failure
while a program one of them started keeps running.
"""

from subprocess import run

from thermur.repo.checkout import Checkout


def main():
    """
    Exits with the status `mise doctor project` exits with where it fails,
    and otherwise with the status of one `mise run` of every row's task but
    `py:combine`, each separated from the next by `:::`.
    """
    if doctor := run(["mise", "doctor", "project"]).returncode:
        raise SystemExit(doctor)

    rows  = [row for row in Checkout().rows if row != "py:combine"]
    tasks = " ::: ".join(rows).split()
    raise SystemExit(
        run(["mise", "run", "--continue-on-error", "--force", *tasks]).returncode
    )


if __name__ == "__main__":
    main()
