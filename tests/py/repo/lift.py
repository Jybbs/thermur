"""
Pins what `lock:lift` reads from each package manager, each answering
through a stand-in program over a copy of the checkout, and what the lift
then prints, writes, and tries:

- The pins `Tools`, `Locked`, `Scripts`, `Builds`, `Cargo`, `Site`, `Actions`,
  `Images`, and `Wrangler` report lagging, those `Site` reports including
  each pin of every package of the site's workspace and each exact release
  `overrides` gives a package, each newest release older than the window
  `[tool.uv]` declares, each beside its newest release's date and the
  advisories the lift clears, and the edits each writes into the copy
- The releases `Site` reads as exact, and the ranges it leaves alone
- The folder `Manager.info` runs `bun info` from, and the one `Site` runs
  each other Bun command from
- The window `[tool.uv]` declares holding the releases `Tools`, `Actions`,
  and `Wrangler` read, short of a pin a lift moved inside it
- The table the lift prints with each recorded hold's reason, the holds
  and recorded holds naming no row, and the pins it lifts short of both
- The commands the write runs, and the trial's verdict in a scratch clone
  beside the major lift whose hold lets the rest pass
"""

from collections.abc     import Callable
from common.declarations import DECLARED
from common.edits        import edit, hold
from common.lags         import BREAKING, uv_lag
from common.stand_ins    import StandIn
from contextlib          import nullcontext
from datetime            import UTC, datetime
from json                import dumps, loads
from pathlib             import Path
from pytest              import MonkeyPatch, fixture, mark, param, raises
from re         import fullmatch
from shlex      import quote
from shutil     import which
from subprocess import CalledProcessError
from tomllib    import loads as from_toml

from thermur.repo.checkout import Checkout
from thermur.repo.checks   import ImageCheck, ParityCheck
from thermur.repo.lift     import (
    Actions,
    Builds,
    Cargo,
    Images,
    Lift,
    Locked,
    Manager,
    Scripts,
    Site,
    Tools,
    Wrangler
)
from thermur.repo.schemas  import Config, Lag, Manifest

ADVISED = {"satori": [{"url": "https://github.com/advisories/GHSA-s"}]}
BRIEF   = ".mise/tasks/gha/brief.py"
CONFIG  = Path(".mise/config.toml")
KIT     = Path("docs/kit/package.json")
NOW     = datetime(2026, 10, 16, tzinfo=UTC)
PACKAGE = Path("docs/package.json")
PAGES   = Path(".github/workflows/pages.yml")

pytestmark = mark.reads(*DECLARED)


@fixture
def answer(stand_in: Callable[[str, str], StandIn]) -> Callable[..., StandIn]:
    """
    Writes stand-in programs that answer by their arguments.

    Returns:
        A writer taking the program's name and, by each `case` pattern its
        arguments may match, the `sh` lines it runs for the first one they
        match, running nothing where none does.
    """
    def write(program: str, *, answers: dict[str, str]) -> StandIn:
        """
        Writes the stand-in `program` running the lines `answers` gives
        beside the first pattern its arguments match.
        """
        return stand_in(
            program,
            'case "$*" in\n'
            + "".join(
                f"  {pattern}) {lines} ;;\n" for pattern, lines in answers.items()
            )
            + "esac"
        )

    return write


@fixture
def recent(checkout: Checkout) -> str:
    """
    Writes the instant half the window the copy's `[tool.uv]` declares ago,
    as a registry dates a release, so a release published then is inside
    the window.
    """
    return f"{datetime.now(UTC) - checkout.manifest.window / 2:%FT%TZ}"


@fixture
def floor(checkout: Checkout) -> Lag:
    """
    Builds the lag lifting the floor `min_version` sets in the copy to the
    last release of the year it names, which no major lift reaches.
    """
    return Lag.declared(
        {CONFIG: r'^min_version\s*=\s*"'},
        current = checkout.config.floor,
        newest  = f"{checkout.config.floor.partition('.')[0]}.99.0",
        pin     = "mise"
    )


def action_tags(checkout: Checkout) -> dict[str, str]:
    """
    Answers tag requests for each repository, including repositories that
    publish several actions under separate paths.
    """
    return {
        "*/" + "/".join(action.split("/")[:2]): printed(f"{commit}\trefs/tags/v1")
        for _, step in checkout.steps
        if step.pin
        for action, commit in [step.pin]
    }


def override(checkout: Checkout, pins: dict[str, str]) -> dict:
    """
    Writes `pins` as the `overrides` of the copy's `docs/package.json`.

    Returns:
        The manifest as written.
    """
    manifest = {**loads(checkout.read(PACKAGE)), "overrides": pins}
    (checkout.root / PACKAGE).write_text(dumps(manifest, indent=4), encoding="utf-8")
    return manifest


def package(name: str, *, uploaded: str, version: str) -> dict:
    """
    Writes one package as `uv tree --format json` lists it under
    `resolution`, carrying one wheel uploaded at `uploaded`.
    """
    return {
        "kind"    : "package",
        "name"    : name,
        "version" : version,
        "wheels"  : [{"upload_time": uploaded}]
    }


def printed(value: object) -> str:
    """
    Writes the `sh` line printing `value`, as JSON unless it is a string.
    """
    return f"printf '%s\\n' {quote(value if isinstance(value, str) else dumps(value))}"


def test_a_checkout_recording_no_holds_lifts_every_pin(checkout: Checkout):
    """
    Asserts that a `pyproject.toml` with no `[tool.thermur.holds]` table
    records no hold, so the lift keeps every lagging pin, names no recorded
    hold stale, and leaves each row's reason empty.
    """
    hold(checkout, {})
    edit(checkout, "pyproject.toml", new="", old="\n[tool.thermur.holds]\n")
    lift = Lift(checkout=checkout, lags=[uv_lag(checkout)])

    assert (lift.recorded, lift.stale, lift.lifted()) == ({}, [], lift.lags)
    assert lift.table(NOW).splitlines()[2].endswith("|  |  |")


def test_a_manager_reading_nothing_of_its_own_reports_no_lag(checkout: Checkout):
    """
    Asserts that the base manager, running no report command of its own,
    reports no pin lagging, the default each manager builds on.
    """
    assert Manager(checkout=checkout).lags == []


def test_a_maturin_lift_updates_the_crate_build_requirement(checkout: Checkout):
    """
    Asserts that the crate builds with the same release of `maturin` that
    mise installs after a lift.
    """
    current = checkout.config.maturin
    for change in Tools(checkout=checkout).edits(current, "9.9.9", "maturin"):
        change.write(checkout.root)

    assert Config.read(checkout.root).maturin == "9.9.9"
    crate = from_toml(checkout.read(Path("crate/pyproject.toml")))
    assert crate["build-system"]["requires"] == ["maturin==9.9.9"]


def test_a_python_lift_within_its_minor_leaves_its_floor(
    answer   : Callable[..., StandIn],
    checkout : Checkout
):
    """
    Asserts that a `python` lift keeping its minor writes the pin alone,
    leaving the `requires-python` floor and every restatement of it as they
    stood.
    """
    python = from_toml(checkout.read(CONFIG))["tools"]["python"]
    patch  = f"{checkout.config.python}.99"
    answer(
        "mise",
        answers = {
            '"outdated --bump --json --no-global"': printed(
                value = {"python": {"latest": patch, "requested": python}}
            ),
            '"outdated "*'  : printed({}),
            '"ls-remote "*' : printed([])
        }
    )
    manifest = checkout.read(Path("pyproject.toml"))

    lags = written(Tools(checkout=checkout).lags, checkout.root)

    assert [lag.files for lag in lags] == [[CONFIG]]
    assert from_toml(checkout.read(CONFIG))["tools"]["python"] == patch
    assert checkout.read(Path("pyproject.toml")) == manifest


@mark.parametrize(
    ("rows", "lifted"),
    [
        param(
            (
                "| Ubuntu {next} | x64 | `ubuntu-{next}` | [x] |",
                "| Ubuntu {version} | x64 | `{image}` | [x] |"
            ),
            True,
            id = "released"
        ),
        param(
            (
                "| Ubuntu {next} ![badge](https://img.shields.io/badge/preview-0969DA) "
                "| x64 | `ubuntu-{next}` | [x] |",
                "| Ubuntu {version} | x64 | `{image}` | [x] |"
            ),
            False,
            id = "previewed"
        ),
        param(("| Ubuntu 20.04 | x64 | `ubuntu-20.04` | [x] |",), False, id="older")
    ]
)
def test_images_reads_the_newest_version_of_the_image_s_family(
    answer   : Callable[..., StandIn],
    checkout : Checkout,
    lifted   : bool,
    pins     : dict[str, str],
    rows     : tuple[str, ...]
):
    """
    Asserts that `Images` reports the runner image the jobs run on where
    the README of `actions/runner-images` gives its family a newer version,
    as a major lift written into every workflow that leaves the jobs on one
    image, and reports nothing where the newer label sits in a preview row
    or the README lists only an older one. A stand-in `gh` answers only the
    raw read of that README, and a label carrying a suffix, an alias, and
    another family never count.
    """
    family, _, version = pins["image"].partition("-")
    lifting            = f"{int(version.partition('.')[0]) + 2}.04"
    readme             = "\n".join(
        [
            "| Image | Architecture | YAML Label | Included Software |",
            "| --- | --- | --- | --- |",
            *(row.format(
                image   = pins["image"],
                next    = lifting,
                version = version
            ) for row in rows),
            "| Ubuntu 99.04 Arm64 | arm64 | `ubuntu-99.04-arm` | [x] |",
            "| Ubuntu 22.04 | x64 | `ubuntu-latest` or `ubuntu-22.04` | [x] |",
            "| Windows Server 2099 | x64 | `windows-2099` | [x] |"
        ]
    )
    answer(
        "gh",
        answers = {
            '"api --header Accept: application/vnd.github.raw+json '
            'repos/actions/runner-images/readme"': printed(readme)
        }
    )

    assert [
        (lag.pin, lag.current, lag.newest, lag.major, lag.files)
        for lag in written(Images(checkout=checkout).lags, checkout.root)
    ] == ([(family, version, lifting, True, [*checkout.workflows])] if lifted else [])
    reread = Checkout(root=checkout.root)

    assert {job.image for _, _, job in reread.jobs} == {
        f"{family}-{lifting}" if lifted else pins["image"]
    }
    assert ImageCheck(checkout=reread).findings == []


def test_a_rust_lift_updates_the_workspace_requirement(checkout: Checkout):
    """
    Asserts that a Rust lift moves both the compiler and the version
    inherited by each workspace member.
    """
    current = from_toml(checkout.read(CONFIG))["tools"]["rust"]["version"]
    for change in Tools(checkout=checkout).edits(current, "1.999.0", "rust"):
        change.write(checkout.root)

    assert from_toml(checkout.read(CONFIG))["tools"]["rust"]["version"] == "1.999.0"
    workspace = from_toml(checkout.read(Path("Cargo.toml")))["workspace"]
    assert workspace["package"]["rust-version"] == "1.999.0"


def test_an_action_under_a_subpath_reads_the_releases_of_its_repository(
    answer   : Callable[..., StandIn],
    checkout : Checkout
):
    """
    Asserts that an action used under a subpath of its repository reads the
    latest release and the tags of the repository its owner and name give,
    reports the lag under the full action, and lifts its pin in the file
    naming it.
    """
    lifted = "b" * 40
    (checkout.root / ".github/workflows/scan.yml").write_text(
        "name: s\non:\n  push:\njobs:\n  a:\n    runs-on: x\n    steps:\n"
        f"      - uses: github/codeql-action/init@{'a' * 40}\n"
    )
    gh = answer(
        "gh",
        answers = {
            "*codeql-action" : printed(
                value = [{"publishedAt": NOW.isoformat(), "tagName": "v4"}]
            ),
            "*"              : printed(
                value = [{"publishedAt": NOW.isoformat(), "tagName": "v1"}]
            )
        }
    )
    answer(
        "git",
        answers = {
            **action_tags(checkout),
            "*/github/codeql-action": printed(f"{lifted}\trefs/tags/v4")
        }
    )

    lags = written(Actions(checkout=checkout).lags, checkout.root)

    assert [(lag.pin, lag.newest, lag.files) for lag in lags] == [
        ("github/codeql-action/init", "v4", [Path(".github/workflows/scan.yml")])
    ]
    assert "--repo github/codeql-action" in " ".join(gh.commands)
    assert f"github/codeql-action/init@{lifted}" in checkout.read(
        Path(".github/workflows/scan.yml")
    )


def test_builds_reads_each_build_pin_against_every_build_pin_unpinned(
    answer      : Callable[..., StandIn],
    checkout    : Checkout,
    monkeypatch : MonkeyPatch,
    pins        : dict[str, str]
):
    """
    Asserts that `Builds` resolves the build requirement and every build
    constraint unpinned together and reports each build pin the resolution
    moves past, a constraint no dependency of hatchling names among them,
    leaving out one it resolves at its pin and one it does not resolve, and
    that writing its edits lifts each constraint in `pyproject.toml`.
    """
    manifest = checkout.manifest
    resolved = checkout.root.parent / "resolved.py"
    tree     = {
        "resolution": {
            "h" : package(
                name     = "hatchling",
                uploaded = "2026-09-20T00:00:00Z",
                version  = pins["hatchling"]
            ),
            "p" : package("pluggy", uploaded="2026-10-15T00:00:00Z", version="9.9.9"),
            "s" : package(
                name     = "setuptools",
                uploaded = "2026-10-16T00:00:00Z",
                version  = "99.0.0"
            )
        }
    }
    monkeypatch.setenv("RESOLVED", str(resolved))
    answer(
        "uv",
        answers = {
            '"tree --format"*': 'for script; do :; done; cat "$script" > "$RESOLVED"; '
            + printed(tree)
        }
    )

    lags = written(Builds(checkout=checkout).lags, checkout.root)

    assert [(lag.pin, lag.current, lag.newest, lag.published) for lag in lags] == [
        ("pluggy", pins["pluggy"], "9.9.9", datetime(2026, 10, 15, tzinfo=UTC)),
        ("setuptools", pins["setuptools"], "99.0.0", datetime(2026, 10, 16, tzinfo=UTC))
    ]
    assert (
        "# dependencies    = "
        + dumps([pin.name for pin in [*manifest.requires, *manifest.constraints]])
    ) in resolved.read_text()
    assert f'# requires-python = ">={manifest.floor}"' in resolved.read_text()
    assert {"pluggy==9.9.9", "setuptools==99.0.0"} <= {
        *map(str, Manifest.read(checkout.root).constraints)
    }


def test_cargo_lifts_stable_workspace_pins_outside_the_window(
    answer   : Callable[..., StandIn],
    checkout : Checkout,
    recent   : str
):
    """
    Asserts that the newest eligible release wins regardless of listing
    order, and a hold on the Rust crate leaves its Python namesake free.
    """
    file     = Path("Cargo.toml")
    before   = from_toml(checkout.read(file))["workspace"]["dependencies"]
    old      = NOW.isoformat()
    releases = [
        {"created_at": old, "version": "9.10.0"},
        {"created_at": old, "version": "10.0.0-rc.1"},
        {"created_at": old, "version": "9.9.0"},
        {"created_at": recent, "version": "10.0.0"}
    ]
    mise = answer(
        "mise",
        answers = {
            '"ls-remote --json cargo:numpy"' : printed(releases),
            '"ls-remote --json cargo:pyo3"'  : printed(releases),
            '"ls-remote --json cargo:"*'     : printed(
                value = [{"created_at": old, "version": "0.0.1"}]
            )
        }
    )
    lags = Cargo(checkout=checkout).lags
    assert mise.commands == [f"mise ls-remote --json cargo:{name}" for name in before]
    assert [(lag.pin, lag.current, lag.newest, lag.published) for lag in lags] == [
        (f"cargo:{name}", before[name].removeprefix("="), "9.10.0", NOW)
        for name in ("numpy", "pyo3")
    ]
    python = Lag(current="1", newest="2", pin="numpy")
    lift   = Lift(checkout=checkout, holds=("cargo:numpy",), lags=[*lags, python])
    assert written(lift.lifted(), checkout.root) == [lags[1], python]
    assert from_toml(checkout.read(file))["workspace"]["dependencies"] == {
        **before,
        "pyo3": "=9.10.0"
    }


def test_images_reports_no_row_for_a_label_holding_more_than_a_family_and_a_version(
    answer   : Callable[..., StandIn],
    checkout : Checkout,
    pins     : dict[str, str]
):
    """
    Asserts that `Images` reports no row where every job runs on a label
    carrying a suffix past its version, such as one ending on `-arm`,
    even where the README gives that label's family a newer version. The
    case fails where the copy holds no workflow, so it cannot pass without
    reading a label.
    """
    assert checkout.workflows

    for path in checkout.workflows:
        edit(
            checkout,
            str(path),
            new = f"&image {pins['image']}-arm",
            old = f"&image {pins['image']}"
        )
    answer(
        "gh",
        answers = {'"api "*': printed("| Ubuntu 99.04 | x64 | `ubuntu-99.04` | [x] |")}
    )

    assert Images(checkout=Checkout(root=checkout.root)).lags == []


@mark.parametrize(
    ("latest", "listed"),
    [
        param("9.0.0", True, id="behind"),
        param(None, True, id="newest"),
        param("9.0.0", False, id="unlisted")
    ]
)
def test_scripts_reads_each_exact_pin_a_task_script_declares(
    answer   : Callable[..., StandIn],
    checkout : Checkout,
    latest   : str | None,
    listed   : bool,
    pins     : dict[str, str]
):
    """
    Asserts that `Scripts` reports the exact pin a task script declares
    where `uv tree --outdated` names a newer release, beside that release's
    upload and each advisory on the script it clears, and that writing its
    edit lifts the pin in the script, whereas a pin at its newest release,
    and one whose package the tree lists for no platform it resolves, make
    no row.
    """
    pinned = pins["minijinja"]
    audit  = {
        "vulnerabilities": [
            {
                "id"           : "GHSA-m",
                "dependency"   : {"name": "minijinja", "version": pinned},
                "fix_versions" : ["9.0.0"]
            }
        ]
    }
    outdated = {
        "resolution": {
            "m": {
                "kind"           : "package",
                "latest_version" : latest,
                "name"           : "minijinja",
                "version"        : pinned
            }
        }
        if listed
        else {}
    }
    resolved = {
        "resolution": {
            "m": package("minijinja", uploaded="2026-10-15T00:00:00Z", version="9.0.0")
        }
    }
    answer(
        "uv",
        answers = {
            '"audit "*"--script "*'  : printed(audit),
            '"tree "*"--outdated"*'  : printed(outdated),
            '"tree "*"--no-locked"*' : printed(resolved)
        }
    )

    lags = written(Scripts(checkout=checkout).lags, checkout.root)

    assert [(lag.pin, lag.current, lag.advisories, lag.published) for lag in lags] == (
        [("minijinja", pinned, ("GHSA-m",), datetime(2026, 10, 15, tzinfo=UTC))]
        if latest and listed
        else []
    )
    assert ('"minijinja==9.0.0"' in checkout.read(
        Path(BRIEF)
    )) is bool(latest and listed)


def test_info_runs_bun_from_the_folder_holding_the_site_s_manifest(
    answer   : Callable[..., StandIn],
    checkout : Checkout
):
    """
    Asserts that `Manager.info` runs `bun info` from the site's folder, the
    one holding `docs/package.json`, through a stand-in `bun` printing the
    folder it runs in. Bun reads the registry from a `bunfig.toml` or an
    `.npmrc` in the folder it runs in, so `bun info` asks the registry that
    `bun outdated` and `bun install` resolve the site's packages from.
    """
    answer("bun", answers={'"info --no-orphans "*': "pwd -P"})

    assert (
        Path(Manager(checkout=checkout).info("vue").strip())
        == checkout.root / checkout.package.folder
    )


def test_locked_reads_each_package_the_upgrade_moves(
    answer   : Callable[..., StandIn],
    checkout : Checkout
):
    """
    Asserts that `Locked` reports each package the dry run of `uv lock
    --upgrade` updates to a newer release, a post release and a final
    release after its prerelease included, leaving out one it adds and
    one it moves back to an older release, as a package the lift upgrades,
    beside the earliest upload of its newest release and each advisory a
    release up to the newest fixes.
    """
    dry_run = (
        "Resolved 3 packages in 1ms\n"
        "Update alpha v1.0.0 -> v1.1.0\n"
        "Add gamma v1.0.0\n"
        "Update delta v2.0.0 -> v1.9.0\n"
        "Update eps v1.0.0 -> v1.0.0.post1\n"
        "Update zeta v3.0.0rc1 -> v3.0.0\n"
        "Update beta-pkg v0.9.0 -> v2.0.0"
    )
    alpha = {"name": "alpha", "version": "1.0.0"}
    audit = {
        "vulnerabilities": [
            {"dependency": alpha, "id": "GHSA-fixed", "fix_versions": ["1.0.5"]},
            {"dependency": alpha, "id": "GHSA-later", "fix_versions": ["1.2.0"]}
        ]
    }
    tree = {
        "resolution": {
            "a" : package("alpha", uploaded="2026-10-07T00:00:00Z", version="1.1.0"),
            "b" : package("beta-pkg", uploaded="2026-10-09T00:00:00Z", version="2.0.0"),
            "e" : package(
                name     = "eps",
                uploaded = "2026-10-11T00:00:00Z",
                version  = "1.0.0.post1"
            ),
            "z" : package("zeta", uploaded="2026-10-12T00:00:00Z", version="3.0.0")
        }
    }
    answer(
        "uv",
        answers = {
            '"lock --dry-run"*' : f"{printed(dry_run)} >&2",
            '"audit "*'         : printed(audit),
            '"tree --format"*'  : printed(tree)
        }
    )

    assert Locked(checkout=checkout).lags == [
        Lag(
            advisories = ("GHSA-fixed",),
            current    = "1.0.0",
            newest     = "1.1.0",
            pin        = "alpha",
            published  = datetime(2026, 10, 7, tzinfo=UTC),
            upgraded   = True
        ),
        Lag(
            current   = "1.0.0",
            newest    = "1.0.0.post1",
            pin       = "eps",
            published = datetime(2026, 10, 11, tzinfo=UTC),
            upgraded  = True
        ),
        Lag(
            current   = "3.0.0rc1",
            newest    = "3.0.0",
            pin       = "zeta",
            published = datetime(2026, 10, 12, tzinfo=UTC),
            upgraded  = True
        ),
        Lag(
            current   = "0.9.0",
            newest    = "2.0.0",
            pin       = "beta-pkg",
            published = datetime(2026, 10, 9, tzinfo=UTC),
            upgraded  = True
        )
    ]


def test_mise_and_bun_hold_their_resolves_to_the_window(checkout: Checkout):
    """
    Asserts that `minimum_release_age` in `.mise/config.toml` and
    `minimumReleaseAge` in the `bunfig.toml` beside `docs/package.json` each
    state the window `[tool.uv]` declares, in days and in seconds, since the
    lift passes neither tool a flag for it.
    """
    window = checkout.manifest.window

    assert from_toml(checkout.read(CONFIG))["settings"]["minimum_release_age"] == (
        f"{window.days}d"
    )
    assert from_toml(checkout.read(checkout.package.folder / "bunfig.toml"))[
        "install"
    ]["minimumReleaseAge"] == int(window.total_seconds())


def test_site_lifts_each_workspace_pin_in_the_manifest_declaring_it(
    answer   : Callable[..., StandIn],
    checkout : Checkout
):
    """
    Asserts that `Site` reports the row `bun outdated --filter=*` prints for
    each package of the workspace, so a pin the kit declares lifts in the
    kit's manifest, and a pin two manifests declare at one release makes one
    row lifting both, the `(peer)` row Bun prints at the installed release
    included, while a row at a release no manifest declares, as a range
    resolves to, makes none, and a peer range opening on the pinned release
    stays as it stood.
    """
    kit = loads(checkout.read(KIT))
    vue = override(checkout, {})["devDependencies"]["vue"]
    zag = kit["dependencies"]["@zag-js/vue"]
    (checkout.root / KIT).write_text(
        dumps(
            {
                **kit,
                "dependencies"     : {
                    **kit["dependencies"],
                    "@zag-js/select": "^1.0.0"
                },
                "devDependencies"  : {"vue": vue},
                "peerDependencies" : {"vue": f"{vue} || ^4.0.0"}
            },
            indent = 4
        ),
        encoding = "utf-8"
    )
    answer(
        "bun",
        answers = {
            '"outdated --no-orphans --filter=*"' : printed(
                value = "| Package | Current | Update | Latest | Workspace |\n"
                "|---------|---------|--------|--------|-----------|\n"
                f"| @zag-js/select | {zag} | 9.9.9 | 9.9.9 | @thermur/kit |\n"
                f"| @zag-js/vue | {zag} | {zag} | 9.9.9 | @thermur/kit |\n"
                f"| vue (dev) | {vue} | {vue} | 9.9.9 | thermur |\n"
                f"| vue (dev) | {vue} | {vue} | 9.9.9 | @thermur/kit |\n"
                f"| vue (peer) | {vue} | 9.9.9 | 9.9.9 | @thermur/kit |"
            ),
            '"info --no-orphans "*'              : printed(
                value = {"9.9.9": "2026-10-13T00:00:00Z"}
            ),
            '"audit --no-orphans --json"'        : printed({}),
            "*": "exit 1"
        }
    )

    lags = written(Site(checkout=checkout).lags, checkout.root)

    assert [(lag.pin, lag.current, lag.files) for lag in lags] == [
        ("@zag-js/vue", zag, [KIT]),
        ("vue", vue, [PACKAGE, KIT])
    ]
    assert loads(checkout.read(KIT)) == {
        **kit,
        "dependencies"     : {
            **kit["dependencies"],
            "@zag-js/select" : "^1.0.0",
            "@zag-js/vue"    : "9.9.9"
        },
        "devDependencies"  : {"vue": "9.9.9"},
        "peerDependencies" : {"vue": f"{vue} || ^4.0.0"}
    }
    assert loads(checkout.read(PACKAGE))["devDependencies"]["vue"] == "9.9.9"


@mark.parametrize(
    ("version", "exact"),
    [
        param("1.2.3", True, id="release"),
        param("2.0.0-alpha.20", True, id="prerelease"),
        param("1.2.3+build.5", True, id="build"),
        param("14", False, id="major"),
        param("1.2", False, id="minor"),
        param("14.x", False, id="x-range"),
        param("1.0.0||2.0.0", False, id="union"),
        param("^14.0.0", False, id="caret"),
        param(">=1", False, id="comparator")
    ]
)
def test_site_reads_only_an_exact_release_as_a_pin(exact: bool, version: str):
    """
    Asserts that `Site.release` matches a whole release, with or without a
    prerelease or a build, and no range Bun takes under `overrides`.
    """
    assert bool(fullmatch(Site.release, version)) is exact


@mark.parametrize(
    ("audited", "after", "cleared"),
    [
        param({}, {}, (), id="no-advisory"),
        param(ADVISED, {}, ("GHSA-s",), id="cleared"),
        param(ADVISED, ADVISED, (), id="persisting")
    ]
)
def test_site_reads_each_package_bun_outdated_lists(
    after    : dict,
    answer   : Callable[..., StandIn],
    audited  : dict,
    checkout : Checkout,
    cleared  : tuple[str, ...]
):
    """
    Asserts that `Site` reports each package `bun outdated` lists under the
    window, with or without its `(dev)` mark, beside the date `bun info`
    gives its newest release. A release Bun marks `*`, the newest the window
    allows, makes a row where it is ahead of the pinned release and none
    where it is the pinned release. `Site` clears an advisory `bun audit`
    reports on one only where the audit of a copy of `docs/` with the lift
    written reports it no longer, a copy holding each workspace package's
    manifest that it resolves only where an advisory names a row, so an
    advisory the lift leaves standing clears nothing.
    """
    pins  = override(checkout, {})["devDependencies"]
    table = (
        "| Package | Current | Update | Latest |\n"
        "|---------|---------|--------|--------|\n"
        f"| knip (dev) | {pins['knip']} | {pins['knip']} | {pins['knip']} * |\n"
        f"| satori (dev) | {pins['satori']} | {pins['satori']} | 0.99.0 |\n"
        f"| vitest (dev) | {pins['vitest']} | {pins['vitest']} * | 9.0.0 * |\n"
        f"| vue | {pins['vue']} | {pins['vue']} | 9.9.9 |"
    )
    times = {
        "0.99.0" : "2026-10-16T08:03:00.061Z",
        "9.0.0"  : "2026-10-01T00:00:00Z",
        "9.9.9"  : "2026-10-13T00:00:00Z"
    }
    lifted = 'grep -q \'"satori"[^,]*"0.99.0"\' package.json'
    bun    = answer(
        "bun",
        answers = {
            '"outdated --no-orphans --filter=*"' : printed(table),
            '"info --no-orphans "*'              : printed(times),
            '"audit --no-orphans --json"': f'case "$PWD" in */thermur-*) {lifted} && '
            f"{printed(after)} || {printed(audited)} ;; *) {printed(audited)} ;; esac",
            '"install --no-orphans --lockfile-only"': "test -f kit/package.json"
        }
    )

    lags = Site(checkout=checkout).lags

    assert [(lag.pin, lag.newest, lag.published, lag.advisories) for lag in lags] == [
        (
            "satori", "0.99.0",
            datetime(2026, 10, 16, 8, 3, 0, 61000, tzinfo=UTC),
            cleared
        ),
        ("vitest", "9.0.0", datetime(2026, 10, 1, tzinfo=UTC), ()),
        ("vue", "9.9.9", datetime(2026, 10, 13, tzinfo=UTC), ())
    ]
    assert ("bun install --no-orphans --lockfile-only" in bun.commands) is bool(audited)


def test_site_makes_one_row_for_each_release_a_workspace_pins_a_package_at(
    answer   : Callable[..., StandIn],
    checkout : Checkout
):
    """
    Asserts that `Site` reports a package two manifests of the workspace pin
    at different releases as one row for each release, each lifting only the
    manifest declaring it, a release opening on the other's included.
    """
    kit = loads(checkout.read(KIT))
    vue = override(checkout, {})["devDependencies"]["vue"]
    (checkout.root / KIT).write_text(
        dumps({**kit, "devDependencies": {"vue": f"{vue}0"}}, indent=4),
        encoding = "utf-8"
    )
    answer(
        "bun",
        answers = {
            '"outdated --no-orphans --filter=*"' : printed(
                value = "| Package | Current | Update | Latest | Workspace |\n"
                "|---------|---------|--------|--------|-----------|\n"
                f"| vue (dev) | {vue} | {vue} | 9.9.9 | thermur |\n"
                f"| vue (dev) | {vue}0 | {vue}0 | 9.9.9 | @thermur/kit |"
            ),
            '"info --no-orphans "*'              : printed(
                value = {"9.9.9": "2026-10-13T00:00:00Z"}
            ),
            '"audit --no-orphans --json"'        : printed({}),
            "*": "exit 1"
        }
    )

    lags = written(Site(checkout=checkout).lags, checkout.root)

    assert [(lag.pin, lag.current, lag.files) for lag in lags] == [
        ("vue", vue, [PACKAGE]),
        ("vue", f"{vue}0", [KIT])
    ]
    assert loads(checkout.read(KIT))["devDependencies"] == {"vue": "9.9.9"}
    assert loads(checkout.read(PACKAGE))["devDependencies"]["vue"] == "9.9.9"


def test_site_reads_each_release_overrides_holds_a_package_to(
    answer   : Callable[..., StandIn],
    checkout : Checkout,
    recent   : str
):
    """
    Asserts that `Site` reports each package `overrides` holds to a release
    behind its newest release outside the window `[tool.uv]` declares, after
    the rows `bun outdated` prints and beside the date `bun info` gives that
    release, and that writing its edit lifts the override. A newest release
    inside the window gives way to the newest one outside it, so an override
    that one is ahead of makes a row and an override at it makes none. A
    prerelease lags its release, while an override at or ahead of its newest
    release makes no row, a release ahead of each prerelease included, and
    so does a package `bun info` dates no release for. `bun info` never runs
    for a caret, an x-range, a bare major, a union opening on a release,
    or a release Semantic Versioning rejects, and a package `bun outdated`
    already lists makes one row, whose edit lifts its override as well.
    """
    vue      = loads(checkout.read(PACKAGE))["devDependencies"]["vue"]
    manifest = override(
        checkout = checkout,
        pins     = {
            "chokidar"   : "2.0.0",
            "esbuild"    : "1.0.0-01",
            "fflate"     : "0.7.5",
            "glob"       : "^14.0.0",
            "knip"       : "6.x",
            "minimatch"  : "11.0.8",
            "picocolors" : "1.0.0",
            "picomatch"  : "4",
            "semver"     : "7.5.2 || 7.6.0",
            "tinyexec"   : "1.0.0",
            "tinyglobby" : "1.0.0-rc.1",
            "ufo"        : "1.0.0",
            "vitepress"  : "2.0.0-alpha.20",
            "vue"        : vue
        }
    )
    old   = "2026-03-02T00:00:00Z"
    times = {
        "chokidar"   : {"2.0.0": old, "2.1.0-beta.1": old},
        "fflate"     : {"0.7.5": old, "0.8.3": "2026-05-16T00:14:03Z"},
        "minimatch"  : {"11.0.8": old, "modified": old},
        "picocolors" : {"1.0.0": old, "1.1.0": recent},
        "tinyexec"   : {"1.0.0": old, "1.0.1": "2026-04-01T00:00:00Z", "1.0.2": recent},
        "tinyglobby" : {"1.0.0": old, "1.0.0-rc.1": old},
        "ufo"        : {},
        "vitepress"  : {"1.6.4": old, "2.0.0-alpha.20": old}
    }
    answer(
        "bun",
        answers = {
            '"outdated --no-orphans --filter=*"'  : printed(
                value = "| Package | Current | Update | Latest |\n"
                "|---------|---------|--------|--------|\n"
                f"| vue (dev) | {vue} | {vue} | 9.9.9 |"
            ),
            **{
                f'"info --no-orphans {name} time --json"': printed(released)
                for name, released in times.items()
            },
            '"info --no-orphans vue time --json"' : printed(
                value = {"9.9.9": "2026-10-13T00:00:00Z"}
            ),
            '"audit --no-orphans --json"'         : printed({}),
            "*": "exit 1"
        }
    )

    lags = written(Site(checkout=checkout).lags, checkout.root)

    assert [(lag.pin, lag.current, lag.newest, lag.published) for lag in lags] == [
        ("vue", vue, "9.9.9", datetime(2026, 10, 13, tzinfo=UTC)),
        ("fflate", "0.7.5", "0.8.3", datetime(2026, 5, 16, 0, 14, 3, tzinfo=UTC)),
        ("tinyexec", "1.0.0", "1.0.1", datetime(2026, 4, 1, tzinfo=UTC)),
        ("tinyglobby", "1.0.0-rc.1", "1.0.0", datetime(2026, 3, 2, tzinfo=UTC))
    ]
    lifted = loads(checkout.read(PACKAGE))
    assert lifted["overrides"] == {
        **manifest["overrides"],
        "fflate"     : "0.8.3",
        "tinyexec"   : "1.0.1",
        "tinyglobby" : "1.0.0",
        "vue"        : "9.9.9"
    }
    assert lifted["devDependencies"]["vue"] == "9.9.9"


@mark.parametrize(
    ("tags", "current"),
    [
        param(
            ["{pin}\trefs/tags/v7", "{pin}\trefs/tags/v7.0.1"],
            "v7.0.1",
            id = "tagged"
        ),
        param([], None, id="untagged")
    ]
)
def test_actions_reads_each_action_its_latest_release_moves(
    answer   : Callable[..., StandIn],
    checkout : Checkout,
    current  : str | None,
    tags     : list[str]
):
    """
    Asserts that `Actions` reports an action whose latest release tags
    a commit other than its pin, naming the current release by the most
    specific tag naming the pinned commit or by the commit's opening, and
    reading an annotated tag as the commit it annotates, while an action
    whose latest release tags its pin makes no row. Writing its edits lifts
    the pin in every file naming it.
    """
    pinned = dict(step.pin for _, step in checkout.steps if step.pin)[
        "actions/upload-artifact"
    ]
    lifted  = "f" * 40
    listing = [
        *(tag.format(pin=pinned) for tag in tags),
        f"{'e' * 40}\trefs/tags/v9.9.9",
        f"{lifted}\trefs/tags/v9.9.9^{{}}"
    ]
    answer(
        "gh",
        answers = {
            "*upload-artifact" : printed(
                value = [{"publishedAt": NOW.isoformat(), "tagName": "v9.9.9"}]
            ),
            "*"                : printed(
                value = [{"publishedAt": NOW.isoformat(), "tagName": "v1"}]
            )
        }
    )
    answer(
        "git",
        answers = {
            **action_tags(checkout),
            "*/actions/upload-artifact": printed("\n".join(listing))
        }
    )

    lags = written(Actions(checkout=checkout).lags, checkout.root)

    assert [(lag.pin, lag.current, lag.newest, lag.files) for lag in lags] == [
        (
            "actions/upload-artifact",
            current or pinned[:7],
            "v9.9.9",
            [
                Path(".github/workflows/ci.yml"),
                Path(".github/workflows/pages.yml")
            ]
        )
    ]
    assert {
        commit
        for _, step in Checkout(root=checkout.root).steps
        if step.pin
        for action, commit in [step.pin]
        if action == "actions/upload-artifact"
    } == {lifted}


@mark.parametrize("ahead", [param(False, id="behind"), param(True, id="ahead")])
def test_actions_reads_the_newest_release_older_than_the_window(
    ahead    : bool,
    answer   : Callable[..., StandIn],
    checkout : Checkout,
    recent   : str
):
    """
    Asserts that `Actions` reads the release whose tag reads as the
    highest version among those `gh release list` dates before the window
    `[tool.uv]` declares, short of a draft and a prerelease, so a release
    inside the window and a fix to an older major published after the newest
    release make no row. A pin a release inside the window tags, as a lift
    inside the window leaves it, makes no row either.
    """
    pinned = dict(step.pin for _, step in checkout.steps if step.pin)[
        "actions/upload-artifact"
    ]
    gh = answer(
        "gh",
        answers = {
            "*upload-artifact" : printed(
                value = [
                    {"publishedAt": recent, "tagName": "v9.0.0"},
                    {"publishedAt": "2026-10-02T00:00:00Z", "tagName": "v7.9.9"},
                    {"publishedAt": "2026-10-01T00:00:00Z", "tagName": "v8.0.0"}
                ]
            ),
            "*"                : printed([])
        }
    )
    answer(
        "git",
        answers = {
            "*/actions/upload-artifact": printed(
                value = "\n".join(
                    [
                        f"{pinned if ahead else 'a' * 40}\trefs/tags/v9.0.0",
                        f"{'b' * 40}\trefs/tags/v7.9.9",
                        f"{'c' * 40}\trefs/tags/v8.0.0"
                    ]
                )
            )
        }
    )

    assert [
        (lag.pin, lag.newest, lag.published) for lag in Actions(checkout=checkout).lags
    ] == (
        []
        if ahead
        else [("actions/upload-artifact", "v8.0.0", datetime(2026, 10, 1, tzinfo=UTC))]
    )
    assert all(
        "release list --exclude-drafts --exclude-pre-releases" in command
        for command in gh.commands
    )


def test_site_runs_each_bun_command_from_the_folder_holding_the_site_s_manifest(
    answer   : Callable[..., StandIn],
    checkout : Checkout
):
    """
    Asserts that `Site` runs `bun outdated --filter=*`, `bun audit
    --json`, and `bun install --lockfile-only` from the folder holding
    `docs/package.json`, in the checkout and in the copy of `docs/` it
    audits the lift in, through a stand-in `bun` that fails and prints no
    report from any other folder. Bun reads the workspace, its lockfile, its
    `bunfig.toml`, and the registry from the folder it runs in, so a command
    run from the checkout's root reads none of them.
    """
    pins = override(checkout, {})["devDependencies"]
    here = (
        f'test "${{PWD##*/}}" = {checkout.package.folder.name} && test -f package.json '
        "&& test -f bunfig.toml "
        "|| { echo elsewhere; exit 1; };"
    )
    table = (
        "| Package | Current | Update | Latest |\n"
        "|---------|---------|--------|--------|\n"
        f"| satori (dev) | {pins['satori']} | {pins['satori']} | 0.99.0 |"
    )
    lifted = 'grep -q \'"satori"[^,]*"0.99.0"\' package.json'
    answer(
        "bun",
        answers = {
            '"outdated --no-orphans --filter=*"' : f"{here} {printed(table)}",
            '"info --no-orphans "*'              : printed({"0.99.0": NOW.isoformat()}),
            '"audit --no-orphans --json"'        : f"{here} {lifted} && {printed({})} "
            f"|| {printed(ADVISED)}",
            '"install --no-orphans --lockfile-only"': here
        }
    )

    assert [(lag.pin, lag.advisories) for lag in Site(checkout=checkout).lags] == [
        ("satori", ("GHSA-s",))
    ]


def test_the_lift_gathers_each_managers_lags_in_the_order_they_are_declared(
    checkout    : Checkout,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that a lift given no lags gathers those of every manager,
    each found as a subclass of `Manager`, in the order the managers are
    declared.
    """
    for manager in Manager.__subclasses__():
        monkeypatch.setattr(
            manager,
            "lags",
            property(
                lambda self: [Lag(current="1", newest="2", pin=type(self).__name__)]
            )
        )

    assert [lag.pin for lag in Lift(checkout=checkout).lags] == [
        "Actions", "Builds", "Cargo", "Images", "Locked",
        "Scripts", "Site", "Tools", "Wrangler"
    ]


@mark.parametrize(
    ("upgraded", "commands"),
    [
        param(
            True,
            [
                "mise lock", "mise install",
                "mise x -- uv lock --no-locked --upgrade-package alpha",
                "mise run lock:sync"
            ],
            id = "upgraded"
        ),
        param(False, ["mise lock", "mise install", "mise run lock:sync"], id="edited")
    ]
)
def test_the_write_lifts_each_pin_then_locks_and_relocks(
    checkout : Checkout,
    commands : list[str],
    mise     : StandIn,
    upgraded : bool
):
    """
    Asserts that the write rewrites each pin the lift lifts, leaving a
    held one, then locks and installs the tools, upgrades each package of
    `uv.lock` the lift moves short of those held, and relocks the rest.
    """
    packages = [
        Lag(
            current  = "1.0",
            newest   = "1.1",
            pin      = pin,
            upgraded = True
        )
        for pin in ("alpha", "beta")
        if upgraded
    ]

    Lift(checkout=checkout, holds=("beta",), lags=[uv_lag(checkout), *packages]).write(
        checkout
    )

    assert Config.read(checkout.root).uv == uv_lag(checkout).newest
    assert mise.commands == commands


@mark.parametrize("mise", [param(BREAKING, id="failing-on-uv")], indirect=True)
def test_a_trial_passes_where_mise_ci_passes_and_isolates_the_major_lift(
    clone : Checkout,
    floor : Lag,
    mise  : StandIn
):
    """
    Asserts that a trial whose lifted clone fails `mise ci` fails, that
    one holding back the major lift breaking it passes, and that the lift
    isolates that lift, trying no major lift `pyproject.toml` records a
    hold on, rebuilding `.venv` before each run of `mise ci` and leaving the
    checkout as it was.
    """
    hold(clone, {"satori": "It breaks"})
    lift = Lift(
        checkout = clone,
        lags     = [floor, Lag(current="1", newest="2", pin="satori"), uv_lag(clone)]
    )

    assert (lift.passes(), lift.passes({"uv"}), lift.isolate()) == (False, True, "uv")
    assert Config.read(clone.root) == clone.config
    assert mise.commands.count("mise x -- uv sync") == mise.commands.count(
        "mise run ci"
    ) == 3


@mark.parametrize(
    "mise",
    [param('[ "$1" = lock ] && exit 1\nexit 0', id="failing-lock")],
    indirect = True
)
def test_a_trial_whose_write_fails_fails_before_mise_ci_and_isolates_nothing(
    clone : Checkout,
    mise  : StandIn
):
    """
    Asserts that a trial whose write stops on a failing command fails
    without running `mise ci`, and that holding back its one major lift
    passes no trial either, so the lift isolates none.
    """
    lift = Lift(checkout=clone, lags=[uv_lag(clone)])

    assert (lift.passes(), lift.isolate()) == (False, None)
    assert "mise run ci" not in mise.commands


def test_the_lift_lifts_each_pin_no_hold_names_and_lists_each_hold_naming_none(
    checkout: Checkout
):
    """
    Asserts that the lift keeps each lagging pin that neither its holds, the
    holds `pyproject.toml` records, nor the pins a trial holds name, a hold
    naming every row carrying the pin, and lists in order each hold and each
    recorded hold naming no row.
    """
    hold(checkout, {"beta": "Gone", "omega": "Gone", "satori": "It breaks"})
    lags = [
        Lag(
            current  = "1",
            newest   = "2",
            pin      = "minijinja",
            upgraded = True
        ),
        Lag(current="1", newest="2", pin="minijinja"),
        Lag(current="1", newest="2", pin="satori"),
        Lag(current="1", newest="2", pin="vue")
    ]
    lift = Lift(checkout=checkout, holds=("zeta", "minijinja", "alpha"), lags=lags)

    assert [lag.pin for lag in lift.lifted()] == ["vue"]
    assert lift.lifted({"vue"}) == []
    assert (lift.unmatched, lift.stale) == (["alpha", "zeta"], ["beta", "omega"])


def test_the_table_lists_each_lag_or_says_none_lags(checkout: Checkout):
    """
    Asserts that the lift prints one Markdown table holding a row for each
    lagging pin under a bolded header, each recorded hold's reason beside
    its pin, and a sentence in its place where no pin lags.
    """
    hold(checkout, {"minijinja": "It breaks"})
    uv = uv_lag(checkout).model_copy(
        update = {"published": datetime(2026, 10, 14, tzinfo=UTC)}
    )
    lags = [
        uv,
        Lag(
            current  = "2.24.0",
            newest   = "2.25.0",
            pin      = "minijinja",
            upgraded = True
        )
    ]

    assert Lift(checkout=checkout, lags=lags).table(NOW).splitlines() == [
        "| **Pin** | **Declared In** | **Current** | **Newest** | **Major** "
        "| **Age in Days** | **Clears** | **Held Because** |",
        "|---|---|---|---|---|---|---|---|",
        f"| `uv` | `.mise/config.toml` | {uv.current} | {uv.newest} | yes | 2 |  |  |",
        "| `minijinja` | `uv.lock` | 2.24.0 | 2.25.0 | no |  |  | It breaks |"
    ]
    assert Lift(checkout=checkout, lags=[]).table(NOW) == (
        "Every pin stands at its newest release."
    )


def test_tools_holds_each_tool_and_the_floor_to_the_window(
    answer   : Callable[..., StandIn],
    checkout : Checkout
):
    """
    Asserts that `Tools` runs `mise outdated` with no
    `MISE_MINIMUM_RELEASE_AGE` set, through a stand-in `mise` failing under
    one, so the window comes from `.mise/config.toml`, and reports only
    a tool whose newest release `mise outdated` lists under the window
    is ahead of its pin. mise also lists a tool and the floor it finds no
    installed release of at the pin itself or at a release behind it, as a
    pin a lift moved inside the window is, and neither makes a row.
    """
    config = checkout.config
    pinned = from_toml(checkout.read(CONFIG))["tools"]
    tools  = {
        "bun"    : {"latest": pinned["bun"], "requested": pinned["bun"]},
        "uv"     : {"latest": "9.0.0", "requested": config.uv},
        "zizmor" : {"latest": "0.0.1", "requested": pinned["zizmor"]}
    }
    floored = {"aqua:jdx/mise": {"latest": config.floor, "requested": config.floor}}
    held    = 'test -z "${MISE_MINIMUM_RELEASE_AGE-}" || exit 1;'
    answer(
        "mise",
        answers = {
            '"outdated --bump --json --no-global"': f"{held} {printed(tools)}",
            f'"outdated --bump --json aqua:jdx/mise@{config.floor}"':
                f"{held} {printed(floored)}",
            '"ls-remote "*': printed([])
        }
    )

    assert [(lag.pin, lag.newest) for lag in Tools(checkout=checkout).lags] == [
        ("uv", "9.0.0")
    ]


@mark.parametrize(
    ("reported", "status", "raised"),
    [
        param(True, 1, False, id="advisory"),
        param(True, 2, True, id="unreachable"),
        param(False, 1, True, id="stale")
    ]
)
def test_the_audit_reads_what_uv_reports_on_an_advisory_and_raises_past_it(
    answer   : Callable[..., StandIn],
    checkout : Checkout,
    raised   : bool,
    reported : bool,
    status   : int
):
    """
    Asserts that a manager reads the advisories `uv audit` prints where
    it exits `1` on finding one, and raises where it exits with any other
    failing status or prints no report, as it does where OSV cannot be
    reached or the lockfile is stale.
    """
    audit = {
        "vulnerabilities": [
            {
                "id"           : "GHSA-a",
                "dependency"   : {"name": "alpha", "version": "1.0.0"},
                "fix_versions" : ["1.0.5"]
            }
        ]
    }
    answer(
        "uv",
        answers = {
            '"audit "*': f"{printed(audit) if reported else 'true'}; exit {status}"
        }
    )

    with raises(CalledProcessError) if raised else nullcontext():
        assert Manager(checkout=checkout).audit().clears("1.0.0", "alpha", "1.1.0") == (
            "GHSA-a",
        )


@mark.parametrize(
    ("answered", "raised"),
    [
        param(printed([]), False, id="unreleased"),
        param("echo 'HTTP 401: Bad credentials' >&2; exit 1", True, id="refused")
    ]
)
def test_an_action_whose_repository_publishes_no_release_makes_no_row(
    answer   : Callable[..., StandIn],
    answered : str,
    checkout : Checkout,
    raised   : bool
):
    """
    Asserts that an action whose repository `gh` lists no release for makes
    no row without reading its tags, which a stand-in `git` failing every
    call stops, whereas a failure of `gh` raises rather than leaving the
    action out of the table unreported. The case fails where the copy holds
    no workflow.
    """
    assert checkout.workflows

    answer("gh", answers={"*": answered})
    answer("git", answers={"*": "exit 1"})

    with raises(CalledProcessError) if raised else nullcontext():
        assert Actions(checkout=checkout).lags == []


def test_tools_lifts_a_tool_its_configuration_pins_through_a_table(
    answer   : Callable[..., StandIn],
    checkout : Checkout
):
    """
    Asserts that a tool `.mise/config.toml` pins through an inline table,
    the form an `os` restriction takes, is lifted at the `version` the table
    names, leaving the rest of the table as it stood.
    """
    zizmor = from_toml(checkout.read(CONFIG))["tools"]["zizmor"]
    edit(
        checkout,
        str(CONFIG),
        new = f'{{ os = ["linux"], version = "{zizmor}" }}',
        old = f'"{zizmor}"'
    )
    answer(
        "mise",
        answers = {
            '"outdated --bump --json --no-global"': printed(
                value = {"zizmor": {"latest": "9.9.9", "requested": zizmor}}
            ),
            '"outdated "*'  : printed({}),
            '"ls-remote "*' : printed([])
        }
    )

    written(Tools(checkout=checkout).lags, checkout.root)

    assert from_toml(checkout.read(CONFIG))["tools"]["zizmor"] == {
        "version" : "9.9.9",
        "os"      : ["linux"]
    }


def test_tools_reads_each_tool_mise_reports_newer_and_the_floor(
    answer   : Callable[..., StandIn],
    checkout : Checkout
):
    """
    Asserts that `Tools` reports each tool `mise outdated --bump` names
    beside the date `mise ls-remote` gives its newest release, or none,
    then the floor under the name `mise`, and that writing its edits lifts
    each pin, the `required-version` restating the `uv` pin among them. A
    `python` lift to another minor moves the `requires-python` floor, each
    restatement `repo:audit` holds to it, and each task script's own floor
    with it, leaving the audit clean.
    """
    config = checkout.config
    pinned = from_toml(checkout.read(CONFIG))["tools"]
    lychee = "lychee"
    tools  = {
        "python" : {"latest": "3.99.0", "requested": pinned["python"]},
        "uv"     : {"latest": "9.0.0", "requested": config.uv},
        lychee   : {"latest": "9.9.9", "requested": pinned[lychee]}
    }
    uv = [
        {"created_at": "2026-01-01T00:00:00Z", "version": "9.0.0-rc.1"},
        {"created_at": "2026-10-14T05:15:30.0Z", "version": "9.0.0"}
    ]
    released = [{"created_at": "2026-10-15T10:13:36Z", "version": "2099.1.0"}]
    floored  = {"aqua:jdx/mise": {"latest": "2099.1.0", "requested": config.floor}}
    answer(
        "mise",
        answers = {
            '"tasks "*': f'exec {quote(which("mise"))} "$@"',
            '"outdated --bump --json --no-global"': printed(tools),
            f'"outdated --bump --json aqua:jdx/mise@{config.floor}"': printed(floored),
            f'"ls-remote --json {lychee}@"*'     : printed([{"version": "9.9.9"}]),
            '"ls-remote --json python@"*'        : printed([{"version": "3.99.0"}]),
            '"ls-remote --json uv@"*'            : printed(uv),
            '"ls-remote --json aqua:jdx/mise@"*' : printed(released)
        }
    )

    lags = written(Tools(checkout=checkout).lags, checkout.root)

    assert [(lag.pin, lag.current, lag.newest, lag.published) for lag in lags] == [
        ("python", pinned["python"], "3.99.0", None),
        ("uv", config.uv, "9.0.0", datetime(2026, 10, 14, 5, 15, 30, tzinfo=UTC)),
        (lychee, pinned[lychee], "9.9.9", None),
        (
            "mise", config.floor, "2099.1.0",
            datetime(2026, 10, 15, 10, 13, 36, tzinfo=UTC)
        )
    ]
    assert Config.read(checkout.root).model_dump(include={"floor", "python", "uv"}) == {
        "floor"  : "2099.1.0",
        "python" : "3.99",
        "uv"     : "9.0.0"
    }
    assert Manifest.read(checkout.root).model_dump(
        include = {"floor", "required_version", "target_version"}
    ) == {"floor": "3.99", "required_version": "==9.0.0", "target_version": "3.99"}
    assert from_toml(checkout.read(CONFIG))["tools"][lychee] == "9.9.9"
    crate = from_toml(checkout.read(Path("crate/pyproject.toml")))
    assert crate["project"]["requires-python"] == ">=3.99"
    assert '# requires-python = ">=3.99"' in checkout.read(Path(BRIEF))
    assert ParityCheck(checkout=Checkout(root=checkout.root)).findings == []


@mark.parametrize(
    "lifted",
    [
        param(True, id="behind"),
        param(False, id="newest"),
        param(None, id="inside the window"),
        param("ahead", id="ahead of the window")
    ]
)
def test_wrangler_reads_the_release_each_step_installs(
    answer   : Callable[..., StandIn],
    checkout : Checkout,
    lifted   : bool | str | None,
    recent   : str
):
    """
    Asserts that `Wrangler` reports the release a step installs wrangler
    at through `wranglerVersion` where `bun info` dates a newer release,
    short of a prerelease, at least the window `[tool.uv]` declares ago,
    beside the date it gives that release, and that writing its edit lifts
    the input, whereas a step at that release, or one whose newer release is
    inside the window, or a step at a release newer than the newest outside
    it, makes no row.
    """
    pinned = next(
        str(step.inputs["wranglerVersion"])
        for _, step in checkout.steps
        if "wranglerVersion" in step.inputs
    )
    aged  = "2026-10-22T14:43:55.825Z"
    times = {"100.0.0-rc.1": aged, "99.0.0": aged}
    if lifted is False:
        times = {"100.0.0-rc.1": aged, pinned: aged}
    if lifted is None:
        times = {"99.0.0": recent, pinned: aged}
    if lifted == "ahead":
        times = {"1.0.0": aged, pinned: recent}
    answer("bun", answers={'"info --no-orphans wrangler time --json"': printed(times)})

    assert [
        (lag.pin, lag.current, lag.newest, lag.files, lag.published)
        for lag in written(Wrangler(checkout=checkout).lags, checkout.root)
    ] == (
        [
            (
                "wrangler", pinned, "99.0.0",
                [PAGES],
                datetime(2026, 10, 22, 14, 43, 55, 825000, tzinfo=UTC)
            )
        ]
        if lifted is True
        else []
    )
    assert ("wranglerVersion : 99.0.0" in checkout.read(PAGES)) is (lifted is True)


def test_wrangler_lifts_a_quoted_release_inside_its_quotes(
    answer   : Callable[..., StandIn],
    checkout : Checkout
):
    """
    Asserts that writing the edit of a release `wranglerVersion` names in
    quotes lifts the release inside them.
    """
    pinned = next(
        str(step.inputs["wranglerVersion"])
        for _, step in Checkout(root=checkout.root).steps
        if "wranglerVersion" in step.inputs
    )
    edit(
        checkout,
        str(PAGES),
        new = f'wranglerVersion : "{pinned}"',
        old = f"wranglerVersion : {pinned}"
    )
    answer(
        "bun",
        answers = {
            '"info --no-orphans wrangler time --json"': printed(
                value = {"99.0.0": "2026-10-22T14:43:55.825Z"}
            )
        }
    )

    written(Wrangler(checkout=Checkout(root=checkout.root)).lags, checkout.root)

    assert 'wranglerVersion : "99.0.0"' in checkout.read(PAGES)


def test_wrangler_reads_nothing_where_no_step_installs_it(
    answer   : Callable[..., StandIn],
    checkout : Checkout
):
    """
    Asserts that `Wrangler` reports no row where no step names
    `wranglerVersion`, asking nothing of a stand-in `bun` that fails every
    call.
    """
    (checkout.root / PAGES).write_text(
        "".join(
            line
            for line in checkout.read(PAGES).splitlines(keepends=True)
            if "wranglerVersion" not in line
        ),
        encoding = "utf-8"
    )
    answer("bun", answers={"*": "exit 1"})

    assert Wrangler(checkout=checkout).lags == []


def written(lags: list[Lag], root: Path) -> list[Lag]:
    """
    Writes every edit of `lags` into the copy at `root`.

    Returns:
        The lags as given.
    """
    for lag in lags:
        lag.write(root)

    return lags
