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
        "../tests/kit/Card.vue", "../tests/site/Card.vue"
    ]
)
def test_the_type_check_refuses_a_single_file_component(
    component    : str,
    pytestconfig : Config,
    site         : Path
):
    """
    Asserts that the type check fails before `tsc` runs, naming each
    single-file component under `.vitepress`, the kit, or either suite under
    `tests/`, including components in hidden source folders.
    """
    (site / component).parent.mkdir(exist_ok=True)
    (site / component).write_text("", encoding="utf-8")
    checked = run_site(site, pytestconfig, "typecheck")

    assert (checked.returncode, checked.stdout) == (1, "")
    assert checked.stderr.rstrip().endswith(component)


def test_the_type_check_skips_ignored_components(pytestconfig: Config, site: Path):
    """
    Asserts that packaged and generated single-file components leave the
    site's TypeScript check free to run.
    """
    (pytestconfig.rootpath / ".gitignore").copy(site.parent / ".gitignore")
    (site / "kit/node_modules").mkdir()
    (site / "kit/node_modules/Packaged.vue").touch()
    (site / ".vitepress/dist").mkdir()
    (site / ".vitepress/dist/Generated.vue").touch()
    checked = run_site(site, pytestconfig, "typecheck")

    assert checked.returncode == 0
    assert checked.stdout.splitlines() == [
        "tsc", "--project", ".vitepress/tsconfig.json", "--marker"
    ]


def test_the_type_check_stops_if_a_source_is_missing(pytestconfig: Config, site: Path):
    """
    Asserts that a failed search stops the check before TypeScript runs.
    """
    (site / "kit").rename(site / "moved")
    checked = run_site(site, pytestconfig, "typecheck")

    assert checked.returncode != 0
    assert checked.stdout == ""
    assert "kit" in checked.stderr
