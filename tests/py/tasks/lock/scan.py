"""
Pins which `AUDIT_IGNORE` ids `lock:scan` passes to `bun audit --ignore`,
and how it fails before the audit on an id a release fixes, naming the
entry and the patched version, or on an id `gh` cannot read, each against a
stand-in `gh`.
"""

from collections.abc  import Callable
from common.stand_ins import StandIn
from common.tasks     import pinned_releases, run_lock
from json             import dumps
from pathlib          import Path
from pytest           import MonkeyPatch, fixture, mark, param
from shlex            import quote
from syrupy.assertion import SnapshotAssertion

MICROMATCH = "GHSA-952p-6rrq-rcjv"
PICOMATCH  = "GHSA-fc5q-39xc-vjpf"


@fixture
def listing(lock_copy: Path) -> str:
    """
    Lists every project pin before the stand-in answers the audit.
    """
    pins  = pinned_releases((lock_copy / ".mise/config.toml").read_text())
    tools = dumps({name: [{"version": version}] for name, version in pins.items()})
    return f'[ "$1" = ls ] && echo {quote(tools)} && exit 0\n'


@fixture
def mise(listing: str, stand_in: Callable[[str, str], StandIn]) -> StandIn:
    """
    Reports a complete, clean scan of the project tools.
    """
    return stand_in(
        "mise",
        listing + """echo '{"vulnerabilities":[],"unchecked":[]}'"""
    )


@mark.usefixtures("mise")
@mark.parametrize(
    "ignored",
    [
        param([], id="empty-list"),
        param([PICOMATCH], id="one-unfixed"),
        param([PICOMATCH, MICROMATCH], id="two-unfixed")
    ]
)
def test_the_scan_sets_aside_each_advisory_no_release_fixes(
    lock_copy   : Path,
    ignored     : list[str],
    monkeypatch : MonkeyPatch,
    snapshot    : SnapshotAssertion,
    stand_in    : Callable[[str, str], StandIn]
):
    """
    Asserts that `lock:scan` reads each `AUDIT_IGNORE` id through `gh api`
    and, while `gh` lists no `first_patched_version` for it, passes it to
    `bun audit` as an `--ignore`, running the plain audit over an empty
    list.
    """
    monkeypatch.setenv("AUDIT_IGNORE", " ".join(ignored))
    programs = {program: stand_in(program, "exit 0") for program in ("bun", "gh")}

    assert run_lock(lock_copy, "scan").returncode == 0
    assert "\n".join(programs["gh"].commands) == snapshot
    assert programs["bun"].commands == [
        "bun audit --no-orphans --cwd docs" + "".join(
            f" --ignore={advisory}" for advisory in ignored
        )
    ]


@mark.usefixtures("mise")
@mark.parametrize(
    ("gh", "reported"),
    [
        param(
            f'[ "$4" = /advisories/{MICROMATCH} ] && echo "micromatch 4.0.8"\nexit 0',
            f"{MICROMATCH} is fixed in micromatch 4.0.8, so delete its"
            " AUDIT_IGNORE entry in .mise/config.toml and lift to the patched release",
            id = "fixed"
        ),
        param(
            f'[ "$4" = /advisories/{MICROMATCH} ] && printf "a 1.0\\nb 2.0\\n"\nexit 0',
            f"{MICROMATCH} is fixed in a 1.0, b 2.0, so delete its"
            " AUDIT_IGNORE entry in .mise/config.toml and lift to the patched release",
            id = "fixed-in-two-packages"
        ),
        param(
            'echo "HTTP 404: Not Found" >&2\nexit 1',
            "HTTP 404: Not Found",
            id = "unreadable"
        )
    ]
)
def test_the_scan_fails_before_auditing_on_an_entry_it_cannot_set_aside(
    lock_copy   : Path,
    gh          : str,
    monkeypatch : MonkeyPatch,
    reported    : str,
    stand_in    : Callable[[str, str], StandIn]
):
    """
    Asserts that an `AUDIT_IGNORE` id for which `gh` lists a patched release
    fails `lock:scan`, which names the entry to delete and the release to
    lift to, and that a `gh api` read failing fails it too, each before the
    task audits `docs/bun.lock`.
    """
    monkeypatch.setenv("AUDIT_IGNORE", f"{PICOMATCH} {MICROMATCH}")
    stand_in("gh", gh)
    bun = stand_in("bun", "exit 0")

    result = run_lock(lock_copy, "scan")

    assert (result.returncode, result.stderr.strip(), bun.commands) == (
        1, reported,
        []
    )


@mark.parametrize(
    ("response", "status"),
    [
        param("", 0, id="empty"),
        param("{}", 0, id="missing-fields"),
        param('{"unchecked":null,"vulnerabilities":[]}', 0, id="malformed"),
        param('{"unchecked":[null],"vulnerabilities":[]}', 0, id="malformed-item"),
        param('{"unchecked":[{"tool":"uv"}],"vulnerabilities":[]}', 0, id="unchecked"),
        param(
            '{"unchecked":[{"tool":"rust","version":"0.0.0"}],"vulnerabilities":[]}',
            0,
            id = "wrong-rust-version"
        ),
        param('{"unchecked":[],"vulnerabilities":[]}', 1, id="unresolved"),
        param('{"unchecked":[],"vulnerabilities":[]}', 2, id="service")
    ]
)
def test_an_incomplete_tool_scan_fails(
    listing   : str,
    lock_copy : Path,
    response  : str,
    stand_in  : Callable[[str, str], StandIn],
    status    : int
):
    """
    Asserts that a failed command or an incomplete response cannot pass.
    """
    tool = stand_in("mise", listing + f"echo {quote(response)}\nexit {status}")

    assert run_lock(lock_copy, "scan").returncode != 0
    assert tool.commands == [
        "mise ls --project --json", "mise audit --no-global --json"
    ]


@mark.parametrize(
    ("extra", "status"),
    [
        param([], 0, id="pinned-rust"),
        param([], 1, id="crate-advisory"),
        param([{"tool": "uv"}], 0, id="rust-and-another-tool")
    ]
)
def test_only_the_pinned_rust_can_be_unchecked_and_crates_must_pass(
    extra     : list[dict],
    listing   : str,
    lock_copy : Path,
    stand_in  : Callable[[str, str], StandIn],
    status    : int
):
    """
    Requires an advisory scan of the locked crates even when mise has no
    advisory source for the pinned Rust toolchain.
    """
    pins     = pinned_releases((lock_copy / ".mise/config.toml").read_text())
    rust     = {"tool": "rust", "version": pins["rust"]}
    response = dumps({"unchecked": [rust, *extra], "vulnerabilities": []})
    stand_in("mise", listing + f"echo {quote(response)}")
    cargo = stand_in("cargo", f"exit {status}")

    assert run_lock(lock_copy, "scan").returncode == (1 if extra else status)
    assert cargo.commands == ([] if extra else ["cargo deny --locked check advisories"])


@mark.parametrize(
    ("change", "status"),
    [
        param({}, 0, id="pending"),
        param({"fixed": ["3.15.4"]}, 1, id="fixed"),
        param({"id": "CVE-2026-19552", "aliases": ["PSF-2026-56"]}, 0, id="renamed"),
        param({"id": "CVE-2026-159501", "aliases": ["PSF-2026-57"]}, 0, id="streams"),
        param({"id": "CVE-2026-0000"}, 1, id="new-advisory"),
        param({"version": "3.15.4"}, 1, id="new-version"),
        param({"tool": "bun"}, 1, id="other-tool")
    ]
)
def test_the_scan_reports_each_tool_finding_and_limits_the_exception(
    change    : dict,
    listing   : str,
    lock_copy : Path,
    stand_in  : Callable[[str, str], StandIn],
    status    : int
):
    """
    Asserts that a fixed release, another tool, another pin or another
    advisory fails the scan even when the other finding has no fix, while an
    excepted advisory reported under another identifier still passes.
    """
    pending = {
        "id"      : "PSF-2026-54",
        "tool"    : "python",
        "url"     : "https://osv.dev/",
        "version" : "3.15.3",
        "aliases" : [],
        "fixed"   : []
    }
    findings = [pending | {"id": "PSF-2026-56"} | change, pending]
    response = dumps({"vulnerabilities": findings, "unchecked": []})
    stand_in("mise", listing + f"echo '{response}'\nexit 1")

    result = run_lock(lock_copy, "scan")

    assert result.returncode == status
    assert all(item["id"] in result.stderr for item in findings)
