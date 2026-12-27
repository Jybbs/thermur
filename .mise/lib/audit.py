"""
Checks only the tools pinned by the project. An incomplete report or a
failed lookup must fail the scan even when mise also lists known findings.
"""

from json       import loads
from pins       import project_pins
from subprocess import run
from sys        import stderr


def main():
    """
    Reports every advisory. The two CPython advisories have no released fix
    on 3.15. A new interpreter or a listed fix ends the exception. OSV.dev
    holds no advisory source for the Rust toolchain, so `mise audit` may
    list `rust` as unchecked.
    """
    project_pins()
    audit = run(
        ["mise", "audit", "--no-global", "--json"],
        capture_output = True,
        text           = True
    )
    if audit.stderr:
        print(audit.stderr, end="", file=stderr)
    if audit.returncode not in (0, 1) or not audit.stdout:
        raise SystemExit("mise audit did not complete")

    report    = loads(audit.stdout)
    findings  = report["vulnerabilities"]
    unchecked = report["unchecked"]
    if not isinstance(findings, list) or not isinstance(unchecked, list):
        raise SystemExit("Invalid mise audit report")
    skipped = [tool for tool in unchecked if tool.partition("@")[0] != "rust"]
    if skipped or audit.returncode and (not findings or audit.stderr):
        raise SystemExit(f"Incomplete mise audit: {report}")

    failed = False
    for finding in findings:
        pending = (
            finding["tool"]        == "python"
            and finding["version"] == "3.15.3"
            and {finding["id"], *finding["aliases"]} & {"PSF-2026-54", "PSF-2026-56"}
            and finding["fixed"]   == []
        )
        print(
            f"{finding['tool']}@{finding['version']}: {finding['id']} "
            f"{finding['url']}" + (" (no fixed release)" if pending else ""),
            file = stderr
        )
        failed |= not pending
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
