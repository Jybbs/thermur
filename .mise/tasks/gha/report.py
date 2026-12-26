#!/usr/bin/env python3
# MISE description = "Write scheduled tasks from mise run reports to the job summary"
"""
Writes a Markdown table listing every task a `mise run --report-file` run
scheduled, beside its status and duration, to `$GITHUB_STEP_SUMMARY`, or
to stdout where that variable is unset. Reads one or more report paths
and skips any path that does not exist, so a summary step running under
`always()` exits cleanly when provisioning failed before `mise run` started.
"""

from contextlib  import nullcontext
from dataclasses import dataclass
from json        import loads
from os          import environ
from pathlib     import Path
from sys         import argv
from typing      import Self


def format_duration(duration_ms: int | None) -> str:
    """
    Formats `duration_ms` in milliseconds below one second, in seconds to
    one decimal place below one minute, in minutes and seconds above it, and
    as an em dash where a report omits a duration.
    """
    if duration_ms is None:
        return "—"

    if duration_ms < 1000:
        return f"{duration_ms}ms"

    tenths          = round(duration_ms / 100)
    minutes, tenths = divmod(tenths, 600)
    seconds         = f"{tenths // 10}.{tenths % 10}s"
    return f"{minutes}m {seconds}" if minutes else seconds


@dataclass(frozen=True, kw_only=True)
class Scheduled:
    """
    One task entry a `mise run --report-file` JSON report records.
    """

    duration_ms : int | None
    name        : str
    status      : str

    @property
    def row(self) -> str:
        """
        Formats the task as one Markdown table row.
        """
        return (
            f"| `{self.name}` | {self.status} | "
            f"{format_duration(self.duration_ms)} |"
        )


@dataclass(frozen=True)
class Report:
    """
    The scheduled tasks gathered from one or more `mise run --report-file`
    reports.
    """

    tasks: tuple[Scheduled, ...]

    @property
    def summary(self) -> str:
        """
        Renders the scheduled tasks as a Markdown table, or an empty string
        where no task was recorded.
        """
        if not self.tasks:
            return ""

        return "\n".join(
            [
                "| **Task** | **Status** | **Duration** |", "|---|---|---|",
                *(task.row for task in self.tasks)
            ]
        )

    @classmethod
    def read(cls, *paths: Path) -> Self:
        """
        Reads every task entry from each existing JSON report in `paths`,
        in order.
        """
        return cls(
            tuple(
                Scheduled(
                    duration_ms = entry.get("duration_ms"),
                    name        = entry["name"],
                    status      = entry["status"]
                )
                for path in paths
                if path.is_file()
                for entry in loads(path.read_text(encoding="utf-8"))["tasks"]
            )
        )

    def write(self) -> int:
        """
        Appends the rendered table to `$GITHUB_STEP_SUMMARY`, or prints it
        where that variable is unset, writing nothing when no tasks were
        recorded.
        """
        if not (rendered := self.summary):
            return 0

        path = environ.get("GITHUB_STEP_SUMMARY")
        with open(path, "a", encoding="utf-8") if path else nullcontext() as page:
            print(rendered, file=page)

        return 0


if __name__ == "__main__":
    raise SystemExit(Report.read(*map(Path, argv[1:])).write())
