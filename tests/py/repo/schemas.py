"""
Pins the records the `repo` tasks read and report:

- What a document's text reads as, the key each field reads, and the path
  its error carries
- What a workflow's jobs, steps, and triggers derive, and the requirements
  a task script declares
- What a `Finding` prints at each level, the findings a `Parity` and an
  `Issue` make, and the holders and the window a `Manifest` names
- The labels a `Template` lists, the rows a `Labels` registry accepts, the
  command a `Label` writes, and the live labels a registry omits
- The keys and values `GithubSettings` accepts, the calls `Toggles` writes,
  the checks a `Ruleset` requires and the call it writes, and the command
  and body each `Request` sends
- The release or range each rule a `Package` reads from `overrides` gives
- The release a requirement pins, whether a `Lag` is major and the row and
  files it names, what an `Edit` writes, the advisories an `Audit` clears,
  and the packages a `Tree` finds
"""

from datetime  import UTC, date, datetime, timedelta
from functools import reduce
from json      import loads as from_json
from packaging.requirements import Requirement
from pathlib                import Path
from pydantic               import AliasPath, ValidationError
from pytest                 import Config, mark, param, raises
from urllib.parse           import unquote
from yaml import safe_load

from thermur.repo.schemas import (
    Action,
    Audit,
    Author,
    Document,
    Edit,
    Finding,
    GithubSettings,
    Guide,
    Issue,
    Job,
    Label,
    Labels,
    Lag,
    Level,
    Lock,
    Manifest,
    Package,
    Parity,
    Request,
    Ruleset,
    Step,
    Task,
    Template,
    Toggles,
    Tree,
    Trigger,
    Workflow,
    read_pin,
    read_yaml
)

ROW      = {"color": "8c055e", "description": "Wrong output", "name": "🐞 bug"}
WORKFLOW = "name: w\non:\n  push:\njobs:\n  a:\n    runs-on: x\n"


def test_a_bypass_actor_naming_no_mode_sends_no_mode():
    """
    Asserts that a bypass actor naming no `actor_id` or `bypass_mode` is
    sent without either rather than with the record's defaults, so the body
    matches the ruleset as written key for key.
    """
    written = {
        "enforcement"   : "active",
        "name"          : "a",
        "target"        : "branch",
        "bypass_actors" : [{"actor_type": "OrganizationAdmin"}],
        "conditions"    : {"ref_name": {"exclude": [], "include": ["refs/heads/a"]}},
        "rules"         : [{"type": "deletion"}]
    }

    assert Ruleset.model_validate(written).request(None).body == written


@mark.parametrize(
    "message",
    [
        param("line\nbreak", id="newline"),
        param("carriage\rreturn", id="carriage-return"),
        param("100%", id="percent"),
        param("a,b:c", id="separators"),
        param("100%0A", id="escape-literal")
    ]
)
def test_an_annotation_stays_on_one_line_and_reads_back(message: str):
    """
    Asserts that a message holding a line break, a `%`, a separator, or the
    literal text of an escape writes an annotation holding no line break,
    from which decoding the escapes reads the message back.
    """
    annotation = Finding(file=Path("pyproject.toml"), message=message).annotation

    assert not {"\n", "\r"} & set(annotation)
    assert unquote(annotation.removeprefix("::error file=pyproject.toml::")) == message


@mark.parametrize(
    ("file", "annotation"),
    [
        param(".mise/bin/prose", "::error file=.mise/bin/prose::m", id="plain"),
        param("a,b:c", "::error file=a%2Cb%3Ac::m", id="separators")
    ]
)
def test_an_annotation_names_its_file_for_the_runner(file: str, annotation: str):
    """
    Asserts that a finding prints as the error annotation GitHub Actions
    places on the file it names, escaping a `,` or a `:` in that name, since
    a workflow command reads either as the end of the property.
    """
    assert Finding(file=Path(file), message="m").annotation == annotation


@mark.parametrize(
    ("copied", "finding"),
    [
        param("3.14", None, id="agrees"),
        param(
            None,
            Finding(
                file    = Path("README.md"),
                message = "The badge is missing, where the manifest reads `3.14`"
            ),
            id = "missing"
        ),
        param(
            "3.13",
            Finding(
                file    = Path("README.md"),
                message = "The badge reads `3.13`, where the manifest reads `3.14`"
            ),
            id = "drifts"
        )
    ]
)
def test_a_parity_names_a_copy_that_drifts(copied: str | None, finding: Finding | None):
    """
    Asserts that a restated declaration reading another value, or missing
    from its file, makes a finding on that file naming both values, and that
    one reading the original value makes none.
    """
    parity = Parity(
        copied   = copied,
        file     = Path("README.md"),
        label    = "The badge",
        origin   = "the manifest",
        original = "3.14"
    )

    assert parity.finding == finding


@mark.parametrize(
    ("document", "field"),
    [
        param(document, name, id=f"{document.__name__}.{name}")
        for document in Document.__subclasses__()
        if "title" in document.model_config
        for name, info in document.model_fields.items()
        if info.is_required() and info.validation_alias
    ]
)
def test_each_required_field_reads_the_key_its_alias_names(
    document     : type[Document],
    field        : str,
    pytestconfig : Config
):
    """
    Asserts that removing the key a required field's alias names from the
    checkout's own file fails validation at exactly that key, so each field
    reads the TOML or YAML key its alias declares.
    """
    alias: AliasPath = document.model_fields[field].validation_alias
    *table, key      = alias.path
    file             = Path(document.model_config["title"])
    parsed           = document.load(
        file.suffix,
        (pytestconfig.rootpath / file).read_text(encoding="utf-8")
    )
    del reduce(dict.__getitem__, table, parsed)[key]

    with raises(ValidationError) as error:
        document.model_validate(parsed)

    assert [detail["loc"] for detail in error.value.errors()] == [tuple(alias.path)]


@mark.parametrize(
    ("names", "holders"),
    [
        param(["Ada"], "Ada", id="one"),
        param(["Ada", "Bea"], "Ada and Bea", id="two"),
        param(["Ada", "Bea", "Cy"], "Ada, Bea, and Cy", id="three")
    ]
)
def test_the_authors_join_the_way_a_copyright_line_names_them(
    names   : list[str],
    holders : str
):
    """
    Asserts that one author reads alone, two join by `and`, and three or
    more join by commas with `and` before the last.
    """
    manifest = Manifest.model_construct(authors=[Author(name=name) for name in names])

    assert manifest.holders == holders


@mark.parametrize(
    ("text", "location", "message"),
    [
        param("name: w\nname: v\n", (), "names `name` more than once", id="unread"),
        param("name: w\non:\n  push:\n", ("jobs",), "Field required", id="invalid"),
        param(
            "name: w\njobs: {}\non: [push, pull_request]\n",
            ("on",),
            "valid frozendict",
            id = "listed-events"
        )
    ]
)
def test_a_yaml_document_reports_its_error_under_its_path(
    location : tuple,
    message  : str,
    text     : str,
    tmp_path : Path
):
    """
    Asserts that a workflow its YAML fails to read, or that fails to
    validate, raises one error titled with the workflow's path from the
    root, located at the field where validation failed and nowhere where
    reading did.
    """
    path = Path(".github/workflows/broken.yml")
    (tmp_path / path.parent).mkdir(parents=True)
    (tmp_path / path).write_text(text)

    with raises(ValidationError) as error:
        Workflow.read(tmp_path, path)

    assert error.value.title == str(path)
    assert [(
        detail["loc"],
        message in detail["msg"]
    ) for detail in error.value.errors()] == [(location, True)]


@mark.parametrize(
    ("needs", "names"),
    [
        param("needs: check", ("check",), id="one"),
        param("needs: [a, b]", ("a", "b"), id="list"),
        param("", (), id="none")
    ]
)
def test_a_job_reads_the_jobs_it_waits_for(needs: str, names: tuple[str, ...]):
    """
    Asserts that a job waiting for one job, written as its key alone, reads
    as waiting for that job, as a job written with a list of keys does.
    """
    assert workflow(f"{WORKFLOW}    {needs}\n").jobs["a"].needs == names


@mark.parametrize(
    ("value", "values"),
    [
        param("${{ matrix.tools }}", ["python uv", "zizmor"], id="matrix"),
        param("${{matrix.tools}}", ["python uv", "zizmor"], id="unspaced"),
        param("${{ matrix.task }}", ["py:check", ""], id="undeclared"),
        param("python uv", ["python uv"], id="literal"),
        param("${{ github.token }}", ["${{ github.token }}"], id="other-context")
    ]
)
def test_a_job_expands_a_matrix_value_across_its_rows(value: str, values: list[str]):
    """
    Asserts that a `${{ matrix.<key> }}` expression takes each row's value
    under the key, or an empty string for a row declaring no such key, and
    that any other value is taken as written.
    """
    job = Job.model_validate(
        {
            "runs-on"  : "x",
            "strategy" : {
                "matrix": {
                    "include": [
                        {"task": "py:check", "tools": "python uv"},
                        {"tools": "zizmor"}
                    ]
                }
            }
        }
    )

    assert job.expand(value) == values


@mark.parametrize(
    ("paths", "file", "matches"),
    [
        param((), "anything.txt", True, id="no-filter"),
        param((".mise/config.toml",), ".mise/config.toml", True, id="exact"),
        param(
            (".github/actions/provision/**",),
            ".github/actions/provision/action.yml",
            True,
            id = "globstar"
        ),
        param(
            (".github/*",),
            ".github/actions/provision/action.yml",
            False,
            id = "one-segment"
        ),
        param(("pyproject.toml",), "uv.lock", False, id="other-file")
    ]
)
def test_a_trigger_matches_the_files_its_globs_name(
    file    : str,
    matches : bool,
    paths   : tuple[str, ...]
):
    """
    Asserts that a filter matches a file a glob names in full, a `**`
    crossing folders and a `*` staying inside one, and that a trigger naming
    no paths matches every file.
    """
    assert Trigger(paths=paths).matches(file) is matches


@mark.parametrize(
    ("file", "matches"),
    [
        param("docs/index.md", False, id="ignored"),
        param("src/thermur/repo/schemas.py", True, id="other-file")
    ]
)
def test_a_trigger_leaves_out_the_files_its_ignore_globs_name(
    file    : str,
    matches : bool
):
    """
    Asserts that a trigger carrying `paths-ignore` leaves out a file a glob
    names in full and still matches a file outside those globs.
    """
    assert Trigger(paths_ignore=("docs/**",)).matches(file) is matches


@mark.parametrize(
    ("events", "pushes"),
    [
        param("  push:\n", True, id="any-push"),
        param("  push:\n    paths: [uv.lock]\n", True, id="filtered-match"),
        param("  push:\n    paths: [docs/**]\n", False, id="filtered-miss"),
        param("  push:\n    paths-ignore: [uv.lock]\n", False, id="ignored"),
        param("  pull_request:\n", False, id="no-push")
    ]
)
def test_a_workflow_runs_on_a_push_its_filter_matches(events: str, pushes: bool):
    """
    Asserts that a push changing a file runs a workflow only where it runs
    on a push whose filter matches the file or names no paths.
    """
    assert workflow(f"name: w\njobs: {{}}\non:\n{events}").pushes("uv.lock") is pushes


def test_a_guide_listing_a_name_in_two_rows_fails_under_its_path(tmp_path: Path):
    """
    Asserts that a guide whose table lists each of two names in two rows
    fails validation at that table, naming both under an error titled with
    the guide's path, rather than keeping whichever row comes last.
    """
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github/CONTRIBUTING.md").write_text(
        "Intro.\n\n| **Label** | **Covers** |\n|---|---|\n"
        "| `🐞 bug` | Stale |\n| `🦜 cli` | Old |\n"
        "| `🐞 bug` | Wrong output |\n| `🦜 cli` | The command line |\n"
    )

    with raises(ValidationError) as error:
        Guide.read(tmp_path)

    assert error.value.title == ".github/CONTRIBUTING.md"
    assert [(detail["loc"], detail["msg"]) for detail in error.value.errors()] == [
        (("labels",), "Value error, names `🐞 bug` and `🦜 cli` more than once")
    ]


@mark.parametrize(
    ("uses", "pin"),
    [
        param(
            "actions/checkout@3d3c42e5",
            ("actions/checkout", "3d3c42e5"),
            id = "pinned"
        ),
        param("$/.github/actions/provision", None, id="self-repository"),
        param("", None, id="shell")
    ]
)
def test_a_step_splits_the_action_from_its_commit(uses: str, pin: tuple | None):
    """
    Asserts that a step naming an action pinned with `@` splits into the
    action and the commit, and that one naming an action of the repository
    or running shell lines holds no pin.
    """
    assert Step(uses=uses).pin == pin


@mark.parametrize(
    ("text", "dependencies"),
    [
        param(
            '#!/bin/sh\n# /// script\n# dependencies = ["minijinja==2.24.0"]\n#\n'
            '# requires-python = ">=3.14"\n# ///\n',
            [Requirement("minijinja==2.24.0")],
            id = "declared"
        ),
        param("#!/bin/sh\n# /// script\n# ///\n", [], id="empty-block"),
        param("#!/bin/sh\ntrue\n", [], id="no-block")
    ]
)
def test_a_task_script_reads_the_requirements_its_metadata_declares(
    dependencies : list[Requirement],
    text         : str,
    tmp_path     : Path
):
    """
    Asserts that a task file's inline metadata reads as the requirements its
    `script` block declares under PEP 723, a comment line holding only `#`
    included, and as none where the file holds no block with a line inside.
    """
    script = tmp_path / "task"
    script.write_text(text)

    assert Task(
        file   = script,
        name   = "t",
        run    = (),
        source = script
    ).dependencies == dependencies


def test_a_guide_reads_each_table_from_its_divider_to_a_blank_line(tmp_path: Path):
    """
    Asserts that the guide reads each table under the header naming it,
    from the row under its divider to the first blank line, keeping a cell
    as written unless one code span fills it, and that a guide carrying no
    table under a header reads that table as empty.
    """
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github/CONTRIBUTING.md").write_text(
        "Intro.\n\n| **Label** | **Covers** |\n|---|---|\n"
        "| `🐞 bug` | Wrong output in `src` |\n| `🦜 cli` | The command line |\n"
        "\n| `📚 docs` | Past the blank line |\n"
    )

    guide = Guide.read(tmp_path)

    assert guide.checks == {}
    assert guide.labels == {
        "🐞 bug" : "Wrong output in `src`",
        "🦜 cli" : "The command line"
    }


@mark.parametrize(
    ("save", "saves"),
    [
        param("'true'", True, id="quoted"),
        param("true", True, id="unquoted"),
        param("'false'", False, id="false")
    ]
)
def test_a_step_reads_its_inputs_as_github_hands_them_to_the_action(
    save  : str,
    saves : bool
):
    """
    Asserts that a step passing `save` as `true`, quoted or not, saves the
    archive, since GitHub hands the action the string either way, and that a
    date passed as an input reads as its text.
    """
    step = workflow(
        text = f"{WORKFLOW}    steps:\n      - uses: $/a\n"
        f"        with: {{ save: {save}, since: 2026-10-01 }}\n"
    ).jobs["a"].steps[0]

    assert (step.saves, step.inputs["since"]) == (saves, "2026-10-01")


def test_a_json_object_at_any_depth_reads_as_a_frozendict(pytestconfig: Config):
    """
    Asserts that a request's body and a ruleset's conditions read every JSON
    object they hold as a `frozendict`, one nested in another or in an array
    included, so the request sending the repository's own settings hashes,
    and that the body encodes the JSON the repository's table dumps to.
    """
    root       = pytestconfig.rootpath
    repository = GithubSettings.read(root).repository
    request    = repository.request
    ruleset    = Ruleset.read(root, Path(".github/rulesets/main.json"))

    assert (
        type(request.body["security_and_analysis"]),
        type(ruleset.conditions["ref_name"]),
        type(ruleset.request(None).body["rules"][0])
    ) == (frozendict, frozendict, frozendict)
    assert hash(request) == hash(repository.request)
    assert from_json(request.payload) == repository.model_dump(mode="json")


def test_a_label_description_runs_to_100_characters():
    """
    Asserts that a description of 100 characters, the most GitHub's label
    API accepts, validates, whereas one of 101 fails at the description.
    """
    assert len(
        Label.model_validate(ROW | {"description": "x" * 100}).description
    ) == 100

    with raises(ValidationError) as error:
        Label.model_validate(ROW | {"description": "x" * 101})

    assert [(detail["loc"], detail["msg"]) for detail in error.value.errors()] == [
        (("description",), "String should have at most 100 characters")
    ]


def test_a_label_writes_the_command_that_creates_or_updates_it():
    """
    Asserts that a label writes the `gh label create --force` command
    carrying its color, its description, and its name, which creates the
    label or updates the one already carrying that name.
    """
    assert Label.model_validate(ROW).command == [
        "gh", "label", "create", "--color", "8c055e",
        "--description", "Wrong output", "--force", "🐞 bug"
    ]


@mark.parametrize(
    ("details", "message"),
    [
        param(
            "Tasks: a:one, a:two",
            "`mise tasks validate` reports `Alias 'x' is used by multiple tasks` on "
            "`a:one` (`Tasks: a:one, a:two`)",
            id = "details"
        ),
        param(
            "",
            "`mise tasks validate` reports `Alias 'x' is used by multiple tasks` on "
            "`a:one`",
            id = "none"
        )
    ]
)
def test_an_issue_reads_as_a_finding_at_its_severity(details: str, message: str):
    """
    Asserts that a problem mise reports on a task reads as a finding at
    the severity mise gives it, naming the task and the message beside any
    details mise adds.
    """
    issue = Issue(
        details  = details,
        message  = "Alias 'x' is used by multiple tasks",
        severity = Level.WARNING,
        task     = "a:one"
    )

    assert issue.finding(Path("t")) == Finding(
        file    = Path("t"),
        level   = Level.WARNING,
        message = message
    )


@mark.parametrize(
    ("data", "errors"),
    [
        param(
            {"labels": [ROW | {"color": "8C055E"}]},
            [(("labels", 0, "color"), "String should match pattern '^[0-9a-f]{6}$'")],
            id = "uppercase-color"
        ),
        param(
            {"labels": [ROW | {"color": "#8c055e"}]},
            [(("labels", 0, "color"), "String should match pattern '^[0-9a-f]{6}$'")],
            id = "hashed-color"
        ),
        param(
            {"labels": [ROW | {"color": "fff"}]},
            [(("labels", 0, "color"), "String should match pattern '^[0-9a-f]{6}$'")],
            id = "short-color"
        ),
        param(
            {"labels": [ROW | {"glyph": "🐞"}]},
            [(("labels", 0, "glyph"), "Extra inputs are not permitted")],
            id = "further-key"
        ),
        param(
            {"labels": [{"color": "8c055e", "name": "🐞 bug"}]},
            [(("labels", 0, "description"), "Field required")],
            id = "missing-description"
        ),
        param(
            {"categories": [], "labels": [ROW]},
            [(("categories",), "Extra inputs are not permitted")],
            id = "key-beside-the-rows"
        ),
        param(
            {"labels": [ROW, ROW | {"color": "0044aa"}]},
            [(("labels",), "Value error, declares the name `🐞 bug` more than once")],
            id = "repeated-name"
        ),
        param(
            {"labels": [ROW, ROW | {"name": "🧰 tooling"}]},
            [(("labels",), "Value error, declares the color `8c055e` more than once")],
            id = "repeated-color"
        ),
        param(
            {"labels": [ROW, ROW]},
            [
                (
                    ("labels",),
                    "Value error, declares the name `🐞 bug` and the color `8c055e` "
                    "more than once"
                )
            ],
            id = "repeated-row"
        )
    ]
)
def test_a_malformed_registry_fails_at_the_key_it_breaks(
    data   : dict[str, list[dict[str, str]]],
    errors : list[tuple[tuple[int | str, ...], str]]
):
    """
    Asserts that a registry holding a color other than six lowercase hex
    digits, a row with a further key or a missing one, a key beside its
    rows, or two labels sharing a name or a color fails validation at the
    key that breaks the rule, with the message a finding then carries.
    """
    with raises(ValidationError) as error:
        Labels.model_validate(data)

    assert [(detail["loc"], detail["msg"]) for detail in error.value.errors()] == errors


def test_a_lag_names_the_files_its_edits_reach_or_the_lock():
    """
    Asserts that a lag names each file its edits reach once, in the order of
    its edits, and `uv.lock` where it carries no edit.
    """
    edits = tuple(
        Edit(
            ahead   = "@",
            current = "a",
            file    = Path(file),
            newest  = "b"
        )
        for file in ("ci.yml", "pages.yml", "ci.yml")
    )

    assert (
        Lag(
            current = "a",
            edits   = edits,
            newest  = "b",
            pin     = "p"
        ).files,
        Lag(
            current  = "1",
            newest   = "2",
            pin      = "p",
            upgraded = True
        ).files
    ) == ([Path("ci.yml"), Path("pages.yml")], [Path("uv.lock")])


@mark.parametrize(
    ("live", "omitted"),
    [
        param(["🐞 bug"], [], id="all-declared"),
        param(
            ["✨feature", "🐞 bug", "🐞bug"],
            ["✨feature", "🐞bug"],
            id = "older-labels"
        ),
        param([], [], id="none-live")
    ]
)
def test_a_registry_omits_each_live_label_it_declares_nowhere(
    live    : list[str],
    omitted : list[str]
):
    """
    Asserts that a registry names each live label it declares no row for, in
    the order the live labels arrive, and none where it declares them all.
    """
    assert Labels.model_validate({"labels": [ROW]}).omits(live) == omitted


@mark.parametrize(
    ("suffix", "text", "value"),
    [
        param(".toml", 'version = "0.1.0"\n', {"version": "0.1.0"}, id="toml"),
        param(
            ".lock",
            '[[package]]\nname = "a"\n',
            {"package": [{"name": "a"}]},
            id = "lock"
        ),
        param(
            ".json",
            '{"on": "push", "version": "0.1.0"}\n',
            {"on": "push", "version": "0.1.0"},
            id = "json"
        ),
        param(
            ".yml",
            "on: push\nversion: 0.1.0\n",
            {"on": "push", "version": "0.1.0"},
            id = "yaml"
        ),
        param(".cff", "version: '0.1.0'\n", {"version": "0.1.0"}, id="cff"),
        param(
            ".md",
            "---\nname: Bug\nlabels: []\n---\n\n---\n\nname: Body\n",
            {"name": "Bug", "labels": []},
            id = "front-matter"
        ),
        param(
            ".cff",
            "date-released: 2026-10-02\n",
            {"date-released": "2026-10-02"},
            id = "date"
        ),
        param(
            ".yml",
            "at: 2026-10-02T10:00:00Z\n",
            {"at": "2026-10-02T10:00:00Z"},
            id = "timestamp"
        )
    ]
)
def test_a_document_reads_the_value_its_suffix_names(
    suffix : str,
    text   : str,
    value  : object
):
    """
    Asserts that a document's text reads as TOML under `.toml` and `.lock`,
    as JSON under `.json`, as YAML under any other suffix, keeping `on`, a
    version, and a date as the strings they are written as, and as the front
    matter alone under `.md`, ending at its first closing `---`.
    """
    assert Document.load(suffix, text) == value


@mark.parametrize(
    ("text", "message"),
    [
        param(
            "a:\n  k: 1\n  k: 2\n",
            "names `k` more than once",
            id = "nested-duplicate"
        ),
        param("a: b: c\n", "mapping values are not allowed here", id="no-context"),
        param(
            "? [a]\n: 1\n",
            "while constructing a mapping, found unhashable key",
            id = "sequence-key"
        ),
        param(
            "? !!seq x\n: 1\n",
            "while constructing a mapping, found unhashable key",
            id = "collection-tagged-key"
        ),
        param(
            "a: !!map foo\n",
            "expected a mapping node, but found scalar",
            id = "tagged-scalar"
        ),
        param(
            "a: !!bool foo\n",
            "could not read 'foo' as the tag 'tag:yaml.org,2002:bool'",
            id = "mistyped-scalar"
        ),
        param(
            "a: !!int ''\n",
            "could not read '' as the tag 'tag:yaml.org,2002:int'",
            id = "empty-tagged-scalar"
        ),
        param(
            "a: !!map [x]\n",
            "expected a mapping node, but found sequence",
            id = "tagged-sequence"
        ),
        param(
            "d: a\x07b\n",
            "unacceptable character #x0007: special characters are not allowed",
            id = "control-character"
        ),
        param(
            'a: "x\n',
            "while scanning a quoted scalar, found unexpected end of stream",
            id = "unclosed-quote"
        ),
        param(
            "[" * 1000 + "]" * 1000,
            "maximum recursion depth exceeded",
            id = "past-the-recursion-limit"
        )
    ]
)
def test_yaml_failing_to_read_names_its_problem_on_one_line(message: str, text: str):
    """
    Asserts that YAML failing to read raises a `ValueError` naming the
    problem on one line, opening on the context the problem arose in where
    the parser reports one, and leaving out where in the text it lies.
    """
    with raises(ValueError) as error:
        read_yaml(text)

    assert str(error.value) == message


@mark.parametrize(
    ("text", "value"),
    [
        param(
            "a: on\nb: off\nc: yes\nd: no\n",
            {
                "a" : "on",
                "b" : "off",
                "c" : "yes",
                "d" : "no"
            },
            id = "text"
        ),
        param(
            "a: true\nb: False\nc: TRUE\n",
            {"a": True, "b": False, "c": True},
            id = "boolean"
        ),
        param(
            "a: &a {k: 1, j: 1}\nb: {<<: *a, k: 2}\n",
            {"a": {"j": 1, "k": 1}, "b": {"j": 1, "k": 2}},
            id = "merge"
        ),
        param(
            "d: !!timestamp 2026-10-02\n",
            {"d": "2026-10-02"},
            id = "tagged-timestamp"
        ),
        param(
            "d: The number\x85  of commits\n",
            {"d": "The number of commits"},
            id = "next-line"
        )
    ]
)
def test_yaml_reads_core_booleans_merges_and_a_next_line(text: str, value: object):
    """
    Asserts that YAML reads only the booleans the YAML 1.2 core schema
    resolves, keeps a timestamp tagged as one as its text, reads a NEL as
    a line break, and reads a key overriding one a merge brings in as no
    repeat.
    """
    assert read_yaml(text) == value


def test_a_markdown_file_opening_on_no_front_matter_fails_to_read():
    """
    Asserts that a Markdown file whose text opens on anything but front
    matter fails to read rather than reading as an empty document.
    """
    with raises(ValueError, match="opens on no front matter"):
        Document.load(".md", "name: Bug\n---\n")


def test_a_package_reads_its_overrides_or_none(pytestconfig: Config):
    """
    Asserts that `Package` reads the release or range each rule of
    `overrides` gives, and reads none where `docs/package.json` declares
    no `overrides`.
    """
    file   = Path(Package.model_config["title"])
    parsed = Package.load(
        file.suffix,
        (pytestconfig.rootpath / file).read_text(encoding="utf-8")
    )
    declared = {**parsed, "overrides": {"fflate": "0.7.5", "glob": "^14.0.0"}}
    absent   = {key: value for key, value in parsed.items() if key != "overrides"}

    assert Package.model_validate(declared).overrides == {
        "fflate" : "0.7.5",
        "glob"   : "^14.0.0"
    }
    assert Package.model_validate(absent).overrides == {}


@mark.parametrize(
    ("labels", "names"),
    [
        param(["🐞 bug", "🦜 cli"], ["🐞 bug", "🦜 cli"], id="list"),
        param("🐞 bug, 🦜 cli", ["🐞 bug", "🦜 cli"], id="comma-delimited"),
        param("🐞 bug", ["🐞 bug"], id="one"),
        param("", [], id="empty")
    ]
)
def test_a_template_reads_its_labels_from_a_list_or_one_string(
    labels : str | list[str],
    names  : list[str]
):
    """
    Asserts that a template's labels read from a list as written, and from
    one string as each name its commas separate with the spaces around it
    removed, so an empty string names none.
    """
    assert Template.model_validate({"labels": labels}).labels == names


def test_a_required_check_naming_no_app_sends_no_app():
    """
    Asserts that a required check naming no `integration_id` is sent without
    one rather than as `null`, which the rulesets API reads as no integer,
    so the body matches the ruleset as written key for key.
    """
    written = {
        "enforcement"   : "active",
        "name"          : "a",
        "target"        : "branch",
        "bypass_actors" : [],
        "conditions"    : {"ref_name": {"exclude": [], "include": ["refs/heads/a"]}},
        "rules"         : [
            {
                "type"       : "required_status_checks",
                "parameters" : {
                    "strict_required_status_checks_policy" : True,
                    "required_status_checks"               : [{"context": "c"}]
                }
            }
        ]
    }

    assert Ruleset.model_validate(written).request(None).body == written


@mark.parametrize(
    ("name", "checks"),
    [
        param(
            "${{ matrix.name }}",
            [("🪵 Lockfiles", "lock:check"), ("🧯 Audit", "repo:audit")],
            id = "matrix"
        ),
        param(
            "Check",
            [("Check", "lock:check"), ("Check", "repo:audit")],
            id = "literal"
        ),
        param("", [("", "lock:check"), ("", "repo:audit")], id="unnamed")
    ]
)
def test_a_job_names_the_check_run_of_each_row_running_a_task(
    checks : list[tuple[str, str]],
    name   : str
):
    """
    Asserts that each row naming a task pairs it with the name its check
    run takes, read through a matrix expression in the job's `name` or as
    written for every row, leaving out a row naming no task.
    """
    job = Job.model_validate(
        {
            "name"     : name,
            "runs-on"  : "x",
            "strategy" : {
                "matrix": {
                    "include": [
                        {"name": "🪵 Lockfiles", "task": "lock:check"},
                        {"name": "🎒 Kit", "tools": "zizmor"},
                        {"name": "🧯 Audit", "task": "repo:audit"}
                    ]
                }
            }
        }
    )

    assert job.checks == checks


@mark.parametrize(
    ("aliases", "command"),
    [
        param(("lockfile",), "mise lockfile", id="alias"),
        param(("lockfile", "lf"), "mise lockfile", id="first-alias"),
        param((), "mise run lock:check", id="none")
    ]
)
def test_a_task_runs_by_its_first_alias_or_by_its_name(
    aliases  : tuple[str, ...],
    command  : str,
    tmp_path : Path
):
    """
    Asserts that a task declaring aliases runs as `mise` and the first of
    them, and that one declaring none runs as `mise run` and its name.
    """
    assert Task(
        aliases = aliases,
        file    = None,
        name    = "lock:check",
        run     = (),
        source  = tmp_path
    ).command == command


def test_a_step_setting_a_number_in_its_env_reads_it_as_a_number():
    """
    Asserts that a step's `env` holding a number, which YAML reads as an
    integer, validates as that integer.
    """
    step = workflow(
        text = f"{WORKFLOW}    steps:\n      - env: {{ RETRIES: 3 }}\n"
    ).jobs["a"].steps[0]

    assert step.env == {"RETRIES": 3}


def test_a_toggle_turns_its_endpoint_on_or_off():
    """
    Asserts that each toggle reads as the endpoint it names, which `PUT`
    turns on and `DELETE` turns off, in the order the record declares its
    fields whatever order the table lists them in.
    """
    toggles = Toggles.model_validate(
        {
            "automated-security-fixes"        : False,
            "immutable-releases"              : True,
            "private-vulnerability-reporting" : True,
            "vulnerability-alerts"            : False
        }
    )

    assert [(call.method, call.endpoint) for call in toggles.requests] == [
        ("DELETE", "automated-security-fixes"),
        ("PUT", "immutable-releases"),
        ("PUT", "private-vulnerability-reporting"),
        ("DELETE", "vulnerability-alerts")
    ]


def test_a_toml_task_declares_no_requirements(tmp_path: Path):
    """
    Asserts that a task declared in TOML, which holds no file of its own,
    declares no requirements.
    """
    assert Task(
        file   = None,
        name   = "t",
        run    = (),
        source = tmp_path
    ).dependencies == []


@mark.parametrize(
    ("old", "new", "locations"),
    [
        param("[token]", "[tokens]", [("token",), ("tokens",)], id="table"),
        param(
            "has_wiki",
            "has_wiky",
            [("repository", "has_wiki"), ("repository", "has_wiky")],
            id = "key"
        ),
        param(
            "immutable-releases",
            "immutable_releases",
            [("toggles", "immutable-releases"), ("toggles", "immutable_releases")],
            id = "toggle"
        ),
        param(
            "sha_pinning_required",
            "sha_pining_required",
            [("actions", "sha_pinning_required"), ("actions", "sha_pining_required")],
            id = "actions"
        ),
        param(
            "secret_scanning ",
            "secret_scaning ",
            [
                ("repository", "security_and_analysis", "secret_scanning"),
                ("repository", "security_and_analysis", "secret_scaning")
            ],
            id = "analysis"
        ),
        param(
            '{ status = "enabled" }\nsecret',
            '{ state = "enabled" }\nsecret',
            [
                ("repository", "security_and_analysis", "secret_scanning", "status"),
                ("repository", "security_and_analysis", "secret_scanning", "state")
            ],
            id = "feature"
        ),
        param(
            "default_workflow_permissions",
            "default_workflow_permisions",
            [
                ("token", "default_workflow_permissions"),
                ("token", "default_workflow_permisions")
            ],
            id = "token"
        )
    ]
)
def test_a_misspelled_table_or_key_fails_the_settings(
    locations    : list[tuple[str, ...]],
    new          : str,
    old          : str,
    pytestconfig : Config
):
    """
    Asserts that a misspelled table, a misspelled key in each table or in
    a feature it nests, and a toggle spelled with the underscore its field
    takes rather than the endpoint's hyphen each fail validation, naming the
    setting missing beside the one the file carries in its place.
    """
    text = (pytestconfig.rootpath / ".github/settings.toml").read_text()

    assert old in text
    with raises(ValidationError) as error:
        GithubSettings.model_validate(
            text.replace(old, new),
            context = {"suffix": ".toml"}
        )

    assert [detail["loc"] for detail in error.value.errors()] == locations


@mark.parametrize(
    ("call", "command", "payload"),
    [
        param(
            Request(body={"names": ["rust"]}, endpoint="topics", method="PUT"),
            [
                "gh", "api", "--input", "-",
                "--method", "PUT", "--silent", "repos/{owner}/{repo}/topics"
            ],
            b'{"names":["rust"]}',
            id = "body"
        ),
        param(
            Request(body={}, endpoint="", method="PATCH"),
            [
                "gh", "api", "--input", "-",
                "--method", "PATCH", "--silent", "repos/{owner}/{repo}"
            ],
            b"{}",
            id = "empty-body"
        ),
        param(
            Request(endpoint="vulnerability-alerts", method="DELETE"),
            [
                "gh", "api", "--method",
                "DELETE", "--silent", "repos/{owner}/{repo}/vulnerability-alerts"
            ],
            None,
            id = "no-body"
        )
    ]
)
def test_a_request_sends_its_body_on_standard_input(
    call    : Request,
    command : list[str],
    payload : bytes | None
):
    """
    Asserts that a request carrying a body, an empty one included, reads
    it from standard input as compact JSON, that one carrying none reads
    nothing, and that an empty endpoint reaches the repository itself.
    """
    assert (call.command, call.payload) == (command, payload)


def test_a_tree_finds_each_package_under_any_spelling_with_its_first_upload():
    """
    Asserts that a tree keeps each package it resolves under its normalized
    name, leaving out the script it is rooted at, and that each reads its
    earliest upload across its source distribution and wheels, or none.
    """
    tree = Tree.model_validate(
        {
            "resolution": {
                "bare"          : {"kind": "package", "name": "bare", "version": "1.0"},
                "pydantic-core" : {
                    "kind"    : "package",
                    "name"    : "pydantic_core",
                    "version" : "2.50.1",
                    "sdist"   : {"upload_time": "2026-10-11T18:40:00Z"},
                    "wheels"  : [
                        {"upload_time": "2026-10-11T18:33:07.153Z"},
                        {"upload_time": None}
                    ]
                },
                "script"        : {"kind": "script"}
            }
        }
    )

    assert sorted(tree.packages) == ["bare", "pydantic-core"]
    assert tree.package("Pydantic.Core").uploaded == datetime(
        2026,
        10,
        11,
        18,
        33,
        7,
        153000,
        tzinfo = UTC
    )
    assert (tree.package("bare").uploaded, tree.package("absent")) == (None, None)


@mark.parametrize(
    ("name", "contexts"),
    [param("main", {"📡 Readout"}, id="main"), param("tags", set(), id="tags")]
)
def test_a_ruleset_reads_the_checks_it_requires(
    contexts     : set[str],
    name         : str,
    pytestconfig : Config
):
    """
    Asserts that the `main` ruleset requires the `📡 Readout` check alone
    and the tag ruleset, holding no `required_status_checks` rule, requires
    none.
    """
    path = Path(f".github/rulesets/{name}.json")

    assert Ruleset.read(pytestconfig.rootpath, path).contexts == contexts


@mark.parametrize(
    ("live", "method", "endpoint"),
    [
        param(24390266, "PUT", "rulesets/24390266", id="update"),
        param(None, "POST", "rulesets", id="create")
    ]
)
def test_a_ruleset_updates_its_live_ruleset_or_creates_one(
    endpoint     : str,
    live         : int | None,
    method       : str,
    pytestconfig : Config
):
    """
    Asserts that a ruleset updates the live ruleset whose id it is handed
    in place and creates itself where it is handed none, sending exactly the
    JSON its file holds, with no default filled in.
    """
    path    = Path(".github/rulesets/main.json")
    request = Ruleset.read(pytestconfig.rootpath, path).request(live)

    assert (request.method, request.endpoint, request.body) == (
        method, endpoint,
        from_json((pytestconfig.rootpath / path).read_text())
    )


def test_a_warning_prints_as_a_warning_annotation():
    """
    Asserts that a finding at the warning level prints as the `warning`
    workflow command, which annotates the file without failing the run.
    """
    finding = Finding(file=Path("a.toml"), level=Level.WARNING, message="m")

    assert finding.annotation == "::warning file=a.toml::m"


@mark.parametrize(
    ("events", "pulls"),
    [
        param("  pull_request:\n", True, id="pull-request"),
        param("  pull_request:\n  push:\n", True, id="both"),
        param("  push:\n", False, id="push")
    ]
)
def test_a_workflow_reads_whether_it_runs_on_a_pull_request(events: str, pulls: bool):
    """
    Asserts that a workflow runs on a pull request only where `pull_request`
    is among its events, whatever else it runs on.
    """
    assert workflow(f"name: w\njobs: {{}}\non:\n{events}").on_pull_request is pulls


@mark.parametrize(
    ("kind", "path"),
    [
        param(Action, Path(".github/actions/provision/action.yml"), id="action"),
        param(Guide, None, id="guide"),
        param(Lock, None, id="lock"),
        param(Workflow, Path(".github/workflows/ci.yml"), id="workflow")
    ]
)
def test_a_document_holding_mappings_hashes_alike_across_reads(
    kind         : type[Document],
    path         : Path | None,
    pytestconfig : Config
):
    """
    Asserts that each document holding its mappings in a `frozendict`, the
    jobs, the matrix rows, and the steps inside it included, hashes, and
    that two reads of one file hash alike.
    """
    root = pytestconfig.rootpath

    assert hash(kind.read(root, path)) == hash(kind.read(root, path))


def test_a_workflow_reads_its_gate_its_rows_and_what_it_saves():
    """
    Asserts that a workflow reads the job under the key `gate`, the jobs
    it waits for, the check run and the task of each row of each job, and
    whether a step passes a composite action `save: 'true'`.
    """
    text = (
        f"{WORKFLOW}    strategy:\n      matrix:\n        include:\n"
        "          - task: lock:check\n    steps:\n"
        "      - uses: $/a\n        with: { save: 'true' }\n"
        "  b:\n    name: B\n    runs-on: x\n    strategy:\n      matrix:\n"
        "        include:\n          - task: py:check\n"
        "  gate:\n    runs-on: x\n"
    )
    read = workflow(text)

    assert (
        read.gate.image,
        list(read.gated),
        read.checks,
        read.saves("$/a"),
        read.saves("$/b")
    ) == ("x", ["a", "b"], [("", "lock:check"), ("B", "py:check")], True, False)
    assert workflow(WORKFLOW).gate is None


@mark.parametrize("table", list(GithubSettings.model_fields))
def test_a_deleted_table_fails_the_settings(pytestconfig: Config, table: str):
    """
    Asserts that a settings file missing any one table fails validation
    naming that table, before any call reaches GitHub.
    """
    parsed = GithubSettings.load(
        ".toml",
        (pytestconfig.rootpath / ".github/settings.toml").read_text(encoding="utf-8")
    )
    del parsed[table]

    with raises(ValidationError) as error:
        GithubSettings.model_validate(parsed)

    assert [detail["loc"] for detail in error.value.errors()] == [(table,)]


@mark.parametrize(
    ("homepage", "address"),
    [
        param("https://thermur.fyi/", "thermur.fyi", id="apex"),
        param("https://jybbs.github.io/thermur/", "jybbs.github.io/thermur", id="path"),
        param("https://thermur.fyi", "thermur.fyi", id="no-slash")
    ]
)
def test_the_homepage_reads_as_github_shows_it(
    address      : str,
    homepage     : str,
    pytestconfig : Config
):
    """
    Asserts that the homepage `repo:rulesets` sends drops the scheme and the
    closing slash of the address `[project.urls]` names, keeping any path,
    and travels beside the description.
    """
    manifest = (
        Manifest.read(pytestconfig.rootpath)
                .model_copy(update={"homepage": homepage})
    )

    assert manifest.address == address
    assert manifest.requests[0].body == {
        "description" : manifest.description,
        "homepage"    : address
    }


@mark.parametrize(
    ("requirement", "pin"),
    [
        param("hatchling==1.32.4", "1.32.4", id="exact"),
        param("hatchling>=1.32", None, id="floor"),
        param("hatchling==1.*", None, id="wildcard"),
        param("hatchling==1.32.4,<2", None, id="range"),
        param("hatchling", None, id="bare")
    ]
)
def test_a_requirement_pins_a_release_only_through_one_exact_specifier(
    requirement : str,
    pin         : str | None
):
    """
    Asserts that a requirement reads as the release it pins only where a
    single `==` specifier carrying no wildcard names it, and as no pin where
    it names a range or nothing at all.
    """
    assert read_pin(Requirement(requirement)) == pin


@mark.parametrize(
    ("current", "newest", "major"),
    [
        param("0.33.1", "0.34.0", True, id="zero-major-minor"),
        param("2026.7.0", "2026.9.0", False, id="calendar"),
        param("3.14.8", "3.15.0", False, id="minor"),
        param("2.24.0", "3.0.1", True, id="major"),
        param("v5.0.1", "v5.2.0", False, id="tagged"),
        param("v5.0.1", "v6.0.0", True, id="tagged-major"),
        param("0.0.3", "0.0.4", True, id="zero-zero-patch"),
        param("2.0.0-alpha.20", "2.0.0", False, id="prerelease"),
        param("26.11.1", "27", True, id="shorter")
    ]
)
def test_a_lift_is_major_where_it_changes_the_left_most_non_zero_part(
    current : str,
    major   : bool,
    newest  : str
):
    """
    Asserts that a lift counts as major exactly where it changes the
    left-most non-zero part of the release, read past a leading `v` and a
    prerelease suffix.
    """
    assert Lag(current=current, newest=newest, pin="p").major is major


def test_an_edit_naming_a_prefix_of_a_longer_release_fails(tmp_path: Path):
    """
    Asserts that an edit whose release only opens a longer one the file
    names, `1.2.3` against `1.2.34`, rewrites nothing and fails naming the
    file, so a lift never lands half a release.
    """
    (tmp_path / "pyproject.toml").write_text('requires = ["hatchling==1.2.34"]\n')

    with raises(ValueError, match="`pyproject.toml` names no `1.2.3` to lift"):
        Edit(
            ahead   = '"hatchling==',
            current = "1.2.3",
            file    = Path("pyproject.toml"),
            newest  = "1.3.0"
        ).write(tmp_path)

    assert "1.2.34" in (tmp_path / "pyproject.toml").read_text()


@mark.parametrize(
    ("published", "reason", "row"),
    [
        param(
            "2026-10-01T12:00:00Z",
            "",
            "| `uv` | `uv.lock` | 0.12.22 | 0.13.1 | yes | 14 | GHSA-1, GHSA-2 |  |",
            id = "dated"
        ),
        param(
            None,
            "",
            "| `uv` | `uv.lock` | 0.12.22 | 0.13.1 | yes |  | GHSA-1, GHSA-2 |  |",
            id = "undated"
        ),
        param(
            None,
            "Held",
            "| `uv` | `uv.lock` | 0.12.22 | 0.13.1 | yes |  | GHSA-1, GHSA-2 | Held |",
            id = "held"
        )
    ]
)
def test_a_lag_writes_its_row_counting_whole_days(
    published : str | None,
    reason    : str,
    row       : str
):
    """
    Asserts that a lag's row counts its newest release's age in whole days
    up to the instant given, leaving the cell empty where no date is known,
    and ends on the reason a recorded hold gives, empty where none does.
    """
    lag = Lag(
        advisories = ("GHSA-1", "GHSA-2"),
        current    = "0.12.22",
        newest     = "0.13.1",
        pin        = "uv",
        published  = published,
        upgraded   = True
    )

    assert lag.row(datetime(2026, 10, 16, 11, tzinfo=UTC), reason) == row


def test_an_edit_writes_the_newest_release_behind_the_text_it_names(tmp_path: Path):
    """
    Asserts that an edit rewrites the release only on the line whose opening
    its pattern matches, `^` matching at each line, and leaves every other
    line naming the same release as it stood.
    """
    (tmp_path / "config.toml").write_text('bun  = "1.4.3"\nnode = "1.4.3"\n')

    Edit(
        ahead   = r'^bun\s*=\s*"',
        current = "1.4.3",
        file    = Path("config.toml"),
        newest  = "1.4.4"
    ).write(tmp_path)

    assert (tmp_path / "config.toml").read_text() == 'bun  = "1.4.4"\nnode = "1.4.3"\n'


def test_reading_yaml_leaves_the_safe_loader_reading_a_date_and_a_boolean():
    """
    Asserts that keeping a timestamp and `on` as their text changes no
    other safe loader, which still reads the timestamp as a date and `on`
    as `True`.
    """
    read_yaml("d: 2026-10-02\non: push\n")

    assert safe_load("d: 2026-10-02\non: push\n") == {
        "d"  : date(2026, 10, 2),
        True : "push"
    }


@mark.parametrize(
    ("name", "current", "newest", "cleared"),
    [
        param("urllib3", "2.2.1", "2.6.3", ("GHSA-a",), id="fixed-within"),
        param("URLLib3", "2.2.1", "2.6.3", ("GHSA-a",), id="spelled-otherwise"),
        param(
            "urllib3",
            "2.2.1.0",
            "2.6.3",
            ("GHSA-a",),
            id = "release-spelled-otherwise"
        ),
        param("urllib3", "2.2.1", "2.2.1.post1", (), id="fix-past-newest"),
        param("urllib3", "2.2.0", "2.6.3", (), id="other-release"),
        param("requests", "2.2.1", "2.6.3", (), id="other-package")
    ]
)
def test_an_audit_clears_each_advisory_a_release_up_to_the_newest_fixes(
    cleared : tuple[str, ...],
    current : str,
    name    : str,
    newest  : str
):
    """
    Asserts that an audit clears an advisory on the package at the release
    the lift moves from, under any spelling of its name or of that release,
    only where one of its fixes falls above that release and no later than
    the newest.
    """
    audit = Audit.model_validate(
        {
            "vulnerabilities": [
                {
                    "id"           : "GHSA-a",
                    "dependency"   : {"name": "urllib3", "version": "2.2.1"},
                    "fix_versions" : ["1.26.19", "2.2.2"]
                }
            ]
        }
    )

    assert audit.clears(current, name, newest) == cleared


def test_the_lock_maps_each_package_to_its_version():
    """
    Asserts that the lock reads each `[[package]]` row of `uv.lock` as its
    name mapped to the version it resolves.
    """
    rows = {
        "package": [{"name": "a", "version": "1.0"}, {"name": "b", "version": "2.0"}]
    }

    assert Lock.model_validate(rows).versions == {"a": "1.0", "b": "2.0"}


def test_the_window_reads_the_duration_exclude_newer_declares(pytestconfig: Config):
    """
    Asserts that `Manifest.window` reads the ISO 8601 duration `[tool.uv]`
    declares as `exclude-newer`, so a window other than the committed one
    reaches each Bun resolve the lift runs.
    """
    parsed = Manifest.load(
        ".toml",
        (pytestconfig.rootpath / "pyproject.toml").read_text(encoding="utf-8")
    )
    parsed["tool"]["uv"]["exclude-newer"] = "P5D"

    assert Manifest.model_validate(parsed).window == timedelta(days=5)


def workflow(text: str) -> Workflow:
    """
    Validates `text` as a workflow file's YAML.
    """
    return Workflow.model_validate(text, context={"suffix": ".yml"})
