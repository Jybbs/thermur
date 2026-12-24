"""
Pins the single-file component the type check refuses before `tsc` runs.
"""

from common.tasks import run_site
from pathlib      import Path
from pytest       import Config, mark


@mark.parametrize(
    "component",
    [
        ".vitepress/Card.vue", "kit/Card.vue", "kit/.hidden/Card.vue",
        "../tests/kit/Card.vue", "../tests/scripts/Card.vue",
        "../tests/site/Card.vue"
    ]
)
def test_the_type_check_refuses_a_single_file_component(
    component    : str,
    pytestconfig : Config,
    site         : Path
):
    """
    Asserts that the type check fails before `tsc` runs, naming each
    single-file component under `.vitepress`, the kit, or any suite under
    `tests/`, including components in hidden source folders.
    """
    (site / component).parent.mkdir(exist_ok=True)
    (site / component).write_text("", encoding="utf-8")
    checked = run_site(site, pytestconfig, "typecheck")

    assert (checked.returncode, checked.stdout) == (1, "")
    assert checked.stderr.rstrip().endswith(component)


def test_the_type_check_skips_ignored_components(pytestconfig: Config, site: Path):
    """
    Asserts that the type check skips files ignored by name and whole
    directories of packaged or generated components.
    """
    ignore = (pytestconfig.rootpath / ".gitignore").copy(site.parent / ".gitignore")
    with ignore.open("a", encoding="utf-8") as rules:
        rules.write("\n/docs/kit/Local.vue\n/tests/site/Local.vue\n")
    (site / "kit/Local.vue").touch()
    (site.parent / "tests/site/Local.vue").touch()
    (site / "kit/node_modules").mkdir()
    (site / "kit/node_modules/Packaged.vue").touch()
    (site / ".vitepress/dist").mkdir()
    (site / ".vitepress/dist/Generated.vue").touch()
    checked = run_site(site, pytestconfig, "typecheck")

    assert checked.returncode == 0
    assert checked.stdout.splitlines() == [
        "tsc", "--project", ".vitepress/tsconfig.json", "--marker",
        "tsc", "--project", "../tests/scripts/tsconfig.json", "--marker"
    ]


@mark.parametrize("name", [".gitignore", ".ignore", ".rgignore"])
def test_the_type_check_ignores_rules_above_the_repository(
    name         : str,
    pytestconfig : Config,
    site         : Path
):
    """
    Asserts that an ignore file in a folder above the repository cannot hide
    a single-file component.
    """
    (site.parent.parent / name).write_text("*.vue\n", encoding="utf-8")
    (site / "kit/Card.vue").touch()
    checked = run_site(site, pytestconfig, "typecheck")

    assert (checked.returncode, checked.stdout) == (1, "")
    assert checked.stderr.rstrip().endswith("kit/Card.vue")


def test_the_type_check_stops_if_a_source_is_missing(pytestconfig: Config, site: Path):
    """
    Asserts that a failed search stops the check before TypeScript runs.
    """
    (site / "kit").rename(site / "moved")
    checked = run_site(site, pytestconfig, "typecheck")

    assert checked.returncode == 2
    assert checked.stdout == ""
    assert "kit" in checked.stderr
