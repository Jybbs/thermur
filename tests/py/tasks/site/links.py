"""
Pins that the link check reads the built site, the README, and the
contributor guide offline.
"""

from collections.abc  import Callable
from common.stand_ins import StandIn
from common.tasks     import run_site
from pathlib          import Path
from pytest           import Config, mark


@mark.parametrize("held", [0, 1])
def test_the_link_check_reads_the_built_site_and_the_guides_offline(
    held         : int,
    pytestconfig : Config,
    site         : Path,
    stand_in     : Callable[[str, str], StandIn]
):
    """
    Asserts that the link check holds each fragment of the README and
    the contributor guide to the headings GitHub writes, then runs lychee
    offline over the built site and both guides whether or not a fragment
    failed, and exits with the fragment check's status. The lychee run skips
    those Markdown fragments, resolves an absolute link under the built
    site, and maps each address under the homepage Node prints onto it.
    """
    dist = site / ".vitepress/dist"
    stand_in("lychee", 'printf "%s\\n" "$@"')
    stand_in(
        "node",
        "[ $# -eq 3 ] && echo https://example.org/ && exit\n"
        f'shift 2; printf "%s\\n" "$@"; exit {held}'
    )
    checked = run_site(site, pytestconfig, "links")

    assert (checked.returncode, checked.stdout.splitlines()) == (
        held,
        [
            "--input-type=module", ".github/README.md", ".github/CONTRIBUTING.md",
            "--exclude", "^file://.*\\.md#", "--fallback-extensions",
            "html", "--include-fragments", "--index-files",
            "index.html", "--no-progress",
            "--offline", "--remap",
            f"^https://example.org/ file://{dist}/",
            "--root-dir",
            str(dist),
            "--marker",
            str(dist),
            "../.github/README.md", "../.github/CONTRIBUTING.md"
        ]
    )
