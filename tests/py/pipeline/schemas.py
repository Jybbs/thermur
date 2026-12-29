"""
Pins the pipeline's records, meaning what a `Run` reads from its clone and
what it refuses, which folders `Subpackage` lists and the steps module each
holds, and which edits change a subpackage's digest, its own or those of the
modules it imports.
"""

from common.declarations import PACKAGED
from common.edits        import append
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib             import Path
from platform            import platform
from pydantic            import ValidationError
from pytest              import Config, MonkeyPatch, mark, param, raises

from thermur.pipeline.schemas  import Run, Subpackage
from thermur.pipeline.settings import Settings
from thermur.repo.checkout     import Checkout

MODULE = '''"""
Holds the stand-in step.
"""


def doubled(value: float) -> float:
    """
    Doubles `value`.
    """
    return value * 2  # The stand-in factor.
'''


pytestmark = mark.reads(*PACKAGED)


@mark.parametrize(
    ("path", "text", "changes"),
    [
        param("module.py", MODULE.replace("* 2", "* 3"), True, id="statement"),
        param("module.py", MODULE.replace("Doubles", "Twice"), False, id="docstring"),
        param(
            "module.py",
            MODULE.replace("stand-in factor", "factor"),
            False,
            id = "comment"
        ),
        param("norms.toml", "factor = 3\n", True, id="data-file"),
        param("added.py", "LIMIT = 1\n", True, id="new-module"),
        param("uv.lock", "version = 1\n", True, id="file-named-uv-lock"),
        param("__pycache__/module.cpython-314.pyc", "\x00", False, id="bytecode")
    ]
)
def test_a_digest_changes_wherever_the_code_does(
    changes  : bool,
    path     : str,
    text     : str,
    tmp_path : Path
):
    """
    Asserts that a subpackage's digest changes with a statement, a data
    file, or a new module, and holds through an edit to a function's
    docstring or a comment and through the bytecode Python writes beside
    a module.
    """
    original = tmp_path / "original"
    original.mkdir()
    (original / "module.py").write_text(MODULE)
    (original / "norms.toml").write_text("factor = 2\n")
    edited = original.copy(tmp_path / "edited")
    (edited / path).parent.mkdir(exist_ok=True)
    (edited / path).write_text(text)

    before, after = (
        Subpackage(folder=folder).digest("lock") for folder in (original, edited)
    )

    assert (after != before) is changes


@mark.parametrize(
    ("path", "text", "changes"),
    [
        param("imported/module.py", "LIMIT = 1\n", True, id="imported-module"),
        param("deeper/module.py", "LIMIT = 1\n", True, id="module-imported-in-turn"),
        param("imported/norms.toml", "factor = 3\n", True, id="imported-data-file"),
        param(
            "deeper/norms.toml",
            "factor = 3\n",
            True,
            id = "data-file-imported-in-turn"
        ),
        param("unimported/module.py", "LIMIT = 1\n", False, id="unimported-module")
    ]
)
def test_a_digest_follows_the_package_imports_of_its_modules(
    changes  : bool,
    path     : str,
    text     : str,
    tmp_path : Path
):
    """
    Asserts that a subpackage's digest changes with a module of another
    subpackage one of its modules imports, a module that module imports
    in turn, and a data file beside either, and holds through an edit to a
    module none of them imports.
    """
    package = tmp_path / "original/thermur"
    for name in ("deeper", "imported", "reader", "unimported"):
        (package / name).mkdir(parents=True)
        (package / name / "module.py").write_text(MODULE)
    (package / "imported/norms.toml").write_text("factor = 2\n")
    (package / "imported/module.py").write_text(
        f"from thermur.deeper import module\n{MODULE}"
    )
    (package / "reader/module.py").write_text(
        "import os\nimport thermur.imported.module\n"
    )
    edited = package.parent.copy(tmp_path / "edited") / "thermur"
    append(Checkout(root=edited), path, text)

    before, after = (
        Subpackage(folder=root / "reader").digest("lock") for root in (package, edited)
    )

    assert (after != before) is changes


@mark.parametrize(
    ("path", "changes"),
    [
        param("compiled/lib.rs", True, id="rust-source"),
        param(f"compiled/native{EXTENSION_SUFFIXES[0]}", True, id="extension"),
        param("unimported/lib.rs", False, id="unimported-rust-source")
    ]
)
def test_a_digest_follows_the_rust_source_of_a_compiled_module(
    changes  : bool,
    path     : str,
    tmp_path : Path
):
    """
    Asserts that a subpackage importing a compiled module digests apart once
    that module's extension or the Rust source beside it changes, and holds
    through an edit to Rust source in a subpackage it never imports.
    """
    package = tmp_path / "original/thermur"
    for name in ("compiled", "reader", "unimported"):
        (package / name).mkdir(parents=True)
        (package / name / "lib.rs").write_text("pub fn doubled() {}\n")
    (package / f"compiled/native{EXTENSION_SUFFIXES[0]}").write_bytes(b"\x7fELF")
    (package / "reader/module.py").write_text("from thermur.compiled import native\n")
    edited = package.parent.copy(tmp_path / "edited") / "thermur"
    append(Checkout(root=edited), path, "\n")

    before, after = (
        Subpackage(folder=root / "reader").digest("lock") for root in (package, edited)
    )

    assert (after != before) is changes


def test_a_digest_changes_with_the_lock_digest(tmp_path: Path):
    """
    Asserts that a subpackage whose files stay unchanged digests apart under
    two digests of `uv.lock`, so a library upgrade computes its steps again.
    """
    (tmp_path / "module.py").write_text(MODULE)
    subpackage = Subpackage(folder=tmp_path)

    assert subpackage.digest("one") != subpackage.digest("two")


def test_a_digest_follows_the_separate_flight_crate(
    monkeypatch : MonkeyPatch,
    tmp_path    : Path
):
    """
    Asserts that importing the flight reaches the installed extension and
    the Rust sources of its crate, even through a second Python module.
    """
    folder = tmp_path / "src/thermur/metrics"
    folder.mkdir(parents=True)
    (folder / "flight.py").write_text("from thermur_core import Flights\n")
    reader = folder.parent / "reader"
    reader.mkdir()
    (reader / "steps.py").write_text("from thermur.metrics.flight import Flight\n")
    inputs = {
        tmp_path / name for name in (
            "Cargo.lock", "Cargo.toml", ".cargo/config.toml",
            "crate/Cargo.toml", "crate/pyproject.toml", "crate/src/flight.rs"
        )
    }
    for source in inputs:
        source.parent.mkdir(exist_ok=True, parents=True)
        source.write_text("original")
    extension = tmp_path / f"thermur_core{EXTENSION_SUFFIXES[0]}"
    extension.write_bytes(b"core")
    monkeypatch.setattr("thermur.pipeline.schemas.files", lambda _: tmp_path)

    package = Subpackage(folder=reader)
    assert inputs | {extension} <= package.reached
    digests = {package.digest("lock")}
    for source in sorted(inputs):
        source.write_text("changed")
        digests.add(package.digest("lock"))
    assert len(digests) == len(inputs) + 1


@mark.parametrize(
    "commit",
    [
        param("fatal: not a git repository", id="an-error-message"),
        param("", id="nothing")
    ]
)
def test_a_run_refuses_a_commit_holding_no_hash(commit: str):
    """
    Asserts that a commit holding anything but hexadecimal digits is
    refused, so a record never carries what git printed in place of a hash.
    """
    with raises(ValidationError):
        Run(commit=commit, lock_digest="0" * 64, settings=Settings())


def test_a_run_reads_its_commit_and_lock_digest_from_its_clone(clone: Checkout):
    """
    Asserts that a run pairs its settings with the commit its clone has
    checked out, the digest of the clone's `uv.lock`, and the running
    platform.
    """
    assert Run.from_checkout(clone, Settings()) == Run(
        commit      = clone.commit,
        lock_digest = clone.lock_digest,
        platform    = platform(),
        settings    = Settings()
    )


def test_listed_holds_every_folder_of_the_package(pytestconfig: Config):
    """
    Asserts that the subpackages listed are every folder under
    `src/thermur`, in name order.
    """
    assert [subpackage.folder for subpackage in Subpackage.listed()] == sorted(
        (pytestconfig.rootpath / "src/thermur").glob("*/")
    )


def test_listed_leaves_out_a_file_at_the_package_s_root(
    monkeypatch : MonkeyPatch,
    tmp_path    : Path
):
    """
    Asserts that a file beside the subpackages, such as the `.DS_Store`
    Finder writes into a folder it opens, lists as no subpackage.
    """
    for name in ("alpha", "beta"):
        (tmp_path / name).mkdir()
    (tmp_path / ".DS_Store").write_bytes(b"\x00")
    monkeypatch.setattr("thermur.pipeline.schemas.files", lambda _: tmp_path)

    assert [subpackage.name for subpackage in Subpackage.listed()] == ["alpha", "beta"]


@mark.parametrize(
    ("files", "steps"),
    [
        param(["steps.py"], "thermur.stand.steps", id="steps"),
        param(["schemas.py"], None, id="no-steps")
    ]
)
def test_steps_names_the_module_a_subpackage_holds(
    files    : list[str],
    steps    : str | None,
    tmp_path : Path
):
    """
    Asserts that a subpackage holding a `steps.py` names its dotted module,
    and that one holding none names nothing.
    """
    folder = tmp_path / "stand"
    folder.mkdir()
    for name in files:
        (folder / name).write_text("")

    assert Subpackage(folder=folder).steps == steps
