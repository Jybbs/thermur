"""
Pins what `gha:report` writes for one or more `mise run --report-file` JSON
reports, how it formats durations and handles missing or empty reports,
where it writes the summary, and that each workflow row records a report
file and summarizes it under `always()`.
"""

from collections.abc import Callable
from json            import dumps
from pathlib         import Path
from pytest          import CaptureFixture, Config, MonkeyPatch, mark, param
from subprocess      import run
from sys             import executable
from types           import ModuleType

from thermur.repo.schemas import Workflow


@mark.parametrize(
    ("duration_ms", "formatted"),
    [
        param(None, "—", id="none"),
        param(0, "0ms", id="zero"),
        param(56, "56ms", id="milliseconds"),
        param(999, "999ms", id="sub-second"),
        param(1000, "1.0s", id="one-second"),
        param(1234, "1.2s", id="seconds"),
        param(60_000, "1m 0.0s", id="one-minute"),
        param(65_432, "1m 5.4s", id="minutes-and-seconds"),
        param(662_000, "11m 2.0s", id="multi-minute")
    ]
)
def test_format_duration_scales_with_magnitude(
    duration_ms : int | None,
    formatted   : str,
    load_task   : Callable[[str], ModuleType]
):
    """
    Asserts that durations print as milliseconds under a second, seconds
    under a minute, minutes and seconds from a minute up, and an em dash
    when omitted.
    """
    module = load_task(".mise/tasks/gha/report.py")

    assert module.format_duration(duration_ms) == formatted


def test_report_appends_to_step_summary_and_runs_as_a_script(
    monkeypatch  : MonkeyPatch,
    pytestconfig : Config,
    tmp_path     : Path
):
    """
    Asserts that running `.mise/tasks/gha/report.py` as a process appends
    its table to `$GITHUB_STEP_SUMMARY` after existing text.
    """
    report = tmp_path / "report.json"
    report.write_text(
        dumps(
            {"tasks": [{"duration_ms": 120, "name": "py:check", "status": "cached"}]}
        ),
        encoding = "utf-8"
    )
    page = tmp_path / "summary.md"
    page.write_text("earlier\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(page))

    completed = run(
        [executable, pytestconfig.rootpath / ".mise/tasks/gha/report.py", report],
        capture_output = True,
        check          = True,
        text           = True
    )

    assert completed.stdout == ""
    assert page.read_text(encoding="utf-8") == (
        "earlier\n"
        "| **Task** | **Status** | **Duration** |\n"
        "|---|---|---|\n"
        "| `py:check` | cached | 120ms |\n"
    )


def test_report_combines_multiple_files_and_skips_missing_ones(
    load_task : Callable[[str], ModuleType],
    tmp_path  : Path
):
    """
    Asserts that `Report.read` concatenates tasks across every existing
    report in order and ignores paths that were never written.
    """
    module = load_task(".mise/tasks/gha/report.py")
    first  = tmp_path / "install.json"
    second = tmp_path / "report.json"
    first.write_text(
        dumps(
            {
                "tasks":
                    [{"duration_ms": 420, "name": "site:install", "status": "passed"}]
            }
        ),
        encoding = "utf-8"
    )
    second.write_text(
        dumps(
            {
                "tasks": [
                    {"duration_ms": 1500, "name": "site:links", "status": "failed"},
                    {"duration_ms": None, "name": "site:after", "status": "not_run"}
                ]
            }
        ),
        encoding = "utf-8"
    )

    assert module.Report.read(first, tmp_path / "missing.json", second).summary == (
        "\n".join(
            [
                "| **Task** | **Status** | **Duration** |", "|---|---|---|",
                "| `site:install` | passed | 420ms |",
                "| `site:links` | failed | 1.5s |",
                "| `site:after` | not_run | — |"
            ]
        )
    )


def test_report_writes_nothing_when_no_tasks_exist(
    capsys      : CaptureFixture[str],
    load_task   : Callable[[str], ModuleType],
    monkeypatch : MonkeyPatch,
    tmp_path    : Path
):
    """
    Asserts that missing report files or reports with no tasks write nothing
    to `$GITHUB_STEP_SUMMARY` or stdout and exit `0`.
    """
    module = load_task(".mise/tasks/gha/report.py")
    page   = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(page))

    assert module.Report.read(tmp_path / "absent.json").write() == 0
    assert not page.exists()
    assert capsys.readouterr().out == ""


@mark.parametrize(
    ("file", "job_key"),
    [
        param("ci.yml", "check", id="ci-check"),
        param("ci.yml", "coverage", id="ci-coverage"),
        param("site.yml", "check", id="site-check"),
        param("site.yml", "links", id="site-links"),
        param("site.yml", "press", id="site-press"),
        param("pages.yml", "press", id="pages-press")
    ]
)
def test_each_row_job_records_a_report_file_and_summarizes_it(
    file         : str,
    job_key      : str,
    pytestconfig : Config
):
    """
    Asserts that every row job passes `--report-file` to every `mise run`
    step it runs and follows with `./.mise/tasks/gha/report.py`.
    """
    workflow  = Workflow.read(pytestconfig.rootpath, Path(".github/workflows", file))
    job       = workflow.jobs[job_key]
    mise_runs = [step for step in job.steps if "mise run" in step.run]

    assert mise_runs
    assert all("--report-file" in step.run for step in mise_runs)
    assert any("./.mise/tasks/gha/report.py" in step.run for step in job.steps)
