"""
Pins what the render task writes and how it reads the copies the
repository holds:

- The identity as JSON, the plume dataset's credit as JSON, the crop with
  the shape of the sample as JSON, the threat with the constants of its air
  as JSON, the conditions of each trial as JSON, the default slots and the
  plan the site's flocks fly as JSON beside one step of three small flocks
  under them and a run of the radio, the zig drawn in place of the key
  moving as the step's own, and each page carrying the definition of every
  study it cites and each region written from its record
- A drifted or missing copy reported, and only a drifted copy written again
- Each marker naming no entry listed on its page, and each region missing
  its pair of markers refused
- The table a region lays a record's fields out as, and the specimens The
  Visual Identity's regions lay the identity out as
"""

from collections.abc     import Callable
from common.declarations import RENDERED
from common.edits        import append, edit, remeasure
from dataclasses         import asdict, fields
from jax                 import numpy as jnp
from jax.random          import key as seeded, uniform
from json                import dumps, loads
from numpy               import asarray, linalg, minimum
from pathlib             import Path
from pydantic            import BaseModel, Field
from pytest              import MonkeyPatch, Subtests, mark, param
from typing              import Annotated

from thermur.controller.components import HardSphere, Home
from thermur.controller.schemas    import Composite, Flock, Radio
from thermur.docs.kit              import Piece
from thermur.docs.measured         import STILL_AIR
from thermur.docs.outputs          import (
    Outputs,
    credited,
    flown,
    normed,
    paired,
    pieces,
    specimens,
    tabled
)
from thermur.docs.pages        import Page
from thermur.docs.still_air    import StillAir, SweepSettings
from thermur.environment.plant import Plant
from thermur.environment.schemas import (
    BASE_K,
    Crop,
    Deposit,
    GRAVITY_M_S2,
    HEAT_CAPACITY_J_KG_K,
    License,
    ParametricThreat,
    Ranges,
    Sample
)
from thermur.identity.schemas  import Identity
from thermur.metrics.norms     import Norm, Norms, Spread
from thermur.metrics.schemas   import Plan
from thermur.metrics.sweep     import CONTROL
from thermur.metrics.trials    import Trial
from thermur.pipeline.settings import Settings
from thermur.repo.checkout     import Checkout
from thermur.repo.schemas      import Finding

# `DATA`, `IDENTITY`, `KIT`, `RULES`, and `STILL_AIR_PAGE` hold the pages whose
# regions the render writes, from the fire data's records, the identity's, the
# kit's, the flight's, and the measured still-air sweep.
DATA           = Path("docs/pages/data/index.md")
IDENTITY       = Path("docs/pages/reference/identity.md")
KIT            = Path("docs/pages/reference/kit.md")
RULES          = Path("docs/pages/methods/rules.md")
STILL_AIR_PAGE = Path("docs/pages/results/still-air.md")

pytestmark = mark.reads(*RENDERED)


class Inner(BaseModel, use_attribute_docstrings=True):
    """
    A record another record nests.
    """

    depth_m: Annotated[float, Field(gt=0, lt=10)] = 1.0
    """
    The depth, in meters.
    """


class Unbounded(BaseModel, use_attribute_docstrings=True):
    """
    A record whose one field sets no bound.
    """

    label: str | None = None
    """
    The label.
    """


class Outer(BaseModel, use_attribute_docstrings=True):
    """
    A record nesting another beside a bounded field and a plain one.
    """

    count: Annotated[int, Field(ge=1, le=5)] = 2
    """
    The count, on
    two lines.
    """

    inner: Inner = Inner()
    """
    The nested record.
    """

    name: str = "plain"
    """
    The name.
    """


def test_a_changed_norm_reaches_every_still_air_region_quoting_it(
    checkout    : Checkout,
    monkeypatch : MonkeyPatch
):
    """
    Asserts that editing a figure in `norms.toml` while `still-air.json`
    keeps the old one makes the still-air page drift, and that rewriting it
    sets the norms table, the scaling table, and the alignment paragraph to
    the new figure.
    """
    edit(
        checkout,
        "src/thermur/metrics/norms.toml",
        new = "figure = 0.9\n",
        old = "figure = 0.96\n"
    )
    monkeypatch.setattr(
        "thermur.metrics.norms.read_text",
        lambda package, name: checkout.read(Path("src", *package.split("."), name))
    )

    assert Outputs(checkout=checkout).write() == [STILL_AIR_PAGE]
    page = checkout.read(STILL_AIR_PAGE)
    assert "| `polarization` | 0.9 | ±0.03, standard deviation |" in page
    mean = loads(
        checkout.read(STILL_AIR)
    )["statistics"]["polarization"]["flocking"][0]["mean"]
    cell = "unread" if mean is None else f"{mean / 0.9:.2f}"
    assert f"| `polarization` | {cell} |" in page
    assert "the starlings' $`0.9 \\pm 0.03`$" in page


def test_a_hand_changed_control_rewrites_the_reading_against_a_critical_point(
    checkout: Checkout
):
    """
    Asserts that moving the control's speed correlation at the largest
    size rewrites the reading against a critical point as the changed sweep
    renders it, leaving the reading of the sweep as it stood nowhere on
    the page.
    """
    stale = StillAir.read(checkout.root).criticality
    remeasure(
        checkout,
        "speed_correlation_ratio",
        flight = CONTROL,
        index  = -1,
        shift  = -0.09
    )
    fresh = StillAir.read(checkout.root).criticality

    assert Outputs(checkout=checkout).write() == [STILL_AIR_PAGE]
    assert fresh != stale
    assert fresh in checkout.read(STILL_AIR_PAGE)
    assert stale not in checkout.read(STILL_AIR_PAGE)


def test_a_hand_changed_still_air_sweep_drifts_the_still_air_page(checkout: Checkout):
    """
    Asserts that moving the polarization the sweep measured at its first
    size, whatever it reads, makes the still-air page drift, and that
    rewriting sets the moved mean in its paragraph and its share of the norm
    in the scaling table, back to zero drift.
    """
    swept = remeasure(checkout, "polarization", shift=0.05)
    point = swept["statistics"]["polarization"]["flocking"][0]
    share = point["mean"] / Norms.shipped().root["polarization"].figure

    assert Outputs(checkout=checkout).drifted == [STILL_AIR_PAGE]
    assert Outputs(checkout=checkout).write() == [STILL_AIR_PAGE]
    assert (
        f"{point['mean']:.2f} at {point['size']:,} drones"
        in checkout.read(STILL_AIR_PAGE)
    )
    assert f"| `polarization` | {share:.2f} |" in checkout.read(STILL_AIR_PAGE)
    assert Outputs(checkout=checkout).drifted == []


@mark.parametrize(
    "stated",
    [
        param(lambda flown: f"first {flown.settled_s:g} s", id="settling"),
        param(lambda flown: f"{flown.alpha_m:g} m", id="border"),
        param(lambda flown: f"radio's {flown.range_m:g} m", id="radio"),
        param(lambda flown: "seven neighbors", id="neighbors"),
        param(lambda flown: "spans ten", id="spans")
    ]
)
def test_the_still_air_page_states_no_setting_a_sweep_records_outside_its_regions(
    checked : Checkout,
    stated  : Callable[[SweepSettings], str]
):
    """
    Asserts that the still-air page's own prose, outside every region
    the render writes, states none of the settling, the border's reach,
    the radio's range, the neighbors read, or the spans as the package's
    defaults set them, spelled as the page would, so a sweep recording other
    settings leaves no figure on the page contradicting its run summary.
    """
    regions = Outputs(checkout=checked).regions[STILL_AIR_PAGE]
    prose   = Page(text=checked.read(STILL_AIR_PAGE)).filled(dict.fromkeys(regions, ""))

    assert stated(SweepSettings.from_defaults()) not in prose


def test_a_missing_or_edited_copy_drifts_and_is_written_again(checkout: Checkout):
    """
    Asserts that a missing identity and a page citing a study it does not
    define both count as drifted, that writing rewrites each while leaving a
    current page untouched, and that a second write finds nothing to write.
    """
    outputs = Outputs(checkout=checkout)
    page    = Path("docs/pages/index.md")
    readme  = (checkout.root / ".github/README.md").stat().st_mtime_ns
    (checkout.root / outputs.identity).unlink()
    append(checkout, str(page), "\nTurns travel[^attanasi2014].\n")

    assert outputs.drifted == [outputs.identity, page]
    assert outputs.write() == [outputs.identity, page]
    assert outputs.write() == []
    assert (checkout.root / ".github/README.md").stat().st_mtime_ns == readme
    assert (
        checkout.read(page)
                .endswith(f"\n\n{checkout.bibliography.cite('attanasi2014')}\n")
    )


def test_a_missing_page_refuses_each_of_its_regions(checkout: Checkout):
    """
    Asserts that every region of a page the checkout no longer holds is
    refused, in the order the page's regions are declared.
    """
    (checkout.root / DATA).unlink()

    assert [finding.message for finding in Outputs(checkout=checkout).refused] == [
        f"`{DATA}` does not carry the opening and then the closing marker of its "
        f"`{name}` region once each, so `mise render` leaves the region as it stands"
        for name in ("credits", "crop", "ranges", "sample", "threat")
    ]


def test_a_norm_row_names_each_part_and_words_an_unstated_one():
    """
    Asserts that each norm lays out as a row naming its statistic, its
    figure with its unit or its lower bound, its spread with the spread's
    kind, its flocks, its system, and a link to its DOI, a spread or a count
    of flocks the source leaves out written as words so no cell is empty.
    """
    table = normed(
        Norms(
            {
                "border_density" : Norm(
                    above  = True,
                    doi    = "10.1/a",
                    figure = 1.0,
                    system = "starlings",
                    unit   = ""
                ),
                "wave_speed_m_s" : Norm(
                    doi    = "10.1/b",
                    figure = 30.0,
                    flocks = 12,
                    kind   = Spread.RANGE,
                    spread = 10.0,
                    system = "starlings",
                    unit   = "m/s"
                )
            }
        )
    )

    assert [row.strip("| ").split(" | ") for row in table.splitlines()[2:]] == [
        [
            "`border_density`", "above 1", "none stated",
            "not stated", "starlings", "[10.1/a](https://doi.org/10.1/a)"
        ],
        [
            "`wave_speed_m_s`", "30 m/s", "±10, half range",
            "12", "starlings", "[10.1/b](https://doi.org/10.1/b)"
        ]
    ]


def test_a_page_git_ignores_is_left_alone(checkout: Checkout):
    """
    Asserts that a Markdown file under a folder `.gitignore` names, such
    as a package's readme under `docs/node_modules/`, is neither read nor
    written, however it cites.
    """
    ignored = checkout.root / "docs/node_modules/package/README.md"
    ignored.parent.mkdir(parents=True)
    ignored.write_text("A study[^smith2020] and another[^cavagna2010].\n")

    outputs = Outputs(checkout=checkout)

    assert (outputs.drifted, outputs.unknown) == ([], [])


def test_a_region_missing_its_pair_of_markers_is_refused_and_left(checkout: Checkout):
    """
    Asserts that a region whose page carries no closing marker is refused,
    naming the page and the region, while the render leaves it as it stands
    and writes the page's other regions.
    """
    edit(checkout, str(DATA), new="", old="<!-- /sample -->")
    edit(checkout, str(DATA), new="| `floor_m` | `0.0` |", old="| `floor_m` | `20.0` |")
    outputs = Outputs(checkout=checkout)

    assert outputs.refused == [
        Finding(
            file    = DATA,
            message = f"`{DATA}` does not carry the opening and then the closing "
            "marker of its `sample` region once each, so `mise render` leaves the "
            "region as it stands"
        )
    ]
    assert outputs.write() == [DATA]
    assert f"\n\n{tabled(Crop)}\n\n" in checkout.read(DATA)
    assert "<!-- /sample -->" not in checkout.read(DATA)


def test_a_sample_s_credit_is_laid_out_line_by_line():
    """
    Asserts that the credit links the dataset's title to its DOI and the
    license to its terms, names the creators, the publisher, and the year,
    and closes on the simulation, its snapshots, and the format, with the
    marker of the snapshots between the first time and the last.
    """
    assert credited(
        Sample(
            dataset = Deposit(
                creators  = ("Ada Author", "Bo Brie"),
                doi       = "10.0000/test",
                publisher = "Test Repository",
                title     = "Test Dataset",
                year      = 1999
            ),
            format     = "Zarr",
            license    = License(address="https://license.test", name="CC0 1.0"),
            simulation = "wrfout_W3F1R0",
            times_s    = (990.0, 1020.0)
        )
    ).split("\n") == [
        "- [Test Dataset](https://doi.org/10.0000/test)",
        "- Created by Ada Author and Bo Brie",
        "- Published by Test Repository in 1999",
        "- Licensed under [CC0 1.0](https://license.test)",
        "- Cut from the dataset's `wrfout_W3F1R0` to 2 snapshots `30 s` apart, from "
        "990\N{NO-BREAK SPACE}s <!-- snapshots --> to 1,020\N{NO-BREAK SPACE}s, and "
        "rewritten as Zarr"
    ]


def test_a_sweep_reports_the_flock_and_its_null_by_rank(checkout: Checkout):
    """
    Asserts that the page distinguishes a missing rank from a flock showing
    no excess and keeps the null separate from both.
    """
    path = checkout.root / STILL_AIR
    page = Path("docs/pages/results/still-air.md")
    path.write_text("{}", encoding="utf-8")
    assert "did not record" in Outputs(checkout=checkout).regions[page]["anisotropy"]

    flock = {
        "above" : False,
        "rank"  : None,
        "error" : [0.01, None],
        "mean"  : [0.3, None],
        "seeds" : [5, 0]
    }
    null = {
        "above" : True,
        "rank"  : 1.3333,
        "error" : [None, 0.01],
        "mean"  : [0.4, 0.2],
        "seeds" : [6, 5]
    }
    sample = {"neighbor": flock, "uniform": null}
    path.write_text(
        dumps({"anisotropy": {"flocking": {"1000": sample}}, "sizes": [1000]}),
        encoding = "utf-8"
    )

    text = Outputs(checkout=checkout).regions[page]["anisotropy"]

    assert "| **Flock rank** | **1,000** |" in text
    assert "| 1 | 0.3000 ± 0.0100 (5) |" in text
    assert "| 2 | unread |" in text
    assert "| First crossing | none |" in text
    assert "| **Uniform null rank** | **1,000** |" in text
    assert "| 1 | 0.4000 (SE unavailable, 6) |" in text
    assert "| 2 | 0.2000 ± 0.0100 (5) |" in text
    assert "| First crossing | 1.33 |" in text
    assert "At 1,000 drones, the flock shows no excess" in text

    unread = {
        "above" : None,
        "rank"  : None,
        "error" : [None, None],
        "mean"  : [None, None],
        "seeds" : [0, 0]
    }
    for neighbor in (null, unread):
        sample = {"neighbor": neighbor, "uniform": flock}
        path.write_text(
            dumps({"anisotropy": {"flocking": {"1000": sample}}, "sizes": [1000]}),
            encoding = "utf-8"
        )
        assert "no excess" not in StillAir.read(checkout.root).anisotropy_section


def test_a_table_names_each_field_beside_its_default_bound_and_description():
    """
    Asserts that a table lays out each field in the order its class declares
    them, a nested record's fields under its name and a dot, each beside its
    default and its bounds in words, lower before upper, and its description
    on one line without its closing period.
    """
    assert tabled(Outer) == "\n".join(
        [
            "| **Field** | **Default** | **Bound** | **Holds** |", "|---|---|---|---|",
            "| `count` | `2` | at least 1 and at most 5 | The count, on two lines |",
            "| `inner.depth_m` | `1.0` | above 0 and below 10 | The depth, in meters |",
            "| `name` | `plain` |  | The name |"
        ]
    )


def test_a_table_of_fields_setting_no_bound_carries_no_bound_column():
    """
    Asserts that a table of fields none of which sets a bound leaves the
    bound column out.
    """
    assert tabled(Unbounded) == "\n".join(
        [
            "| **Field** | **Default** | **Holds** |", "|---|---|---|",
            "| `label` | `None` | The label |"
        ]
    )


def test_a_zig_drawn_in_place_of_the_key_steps_as_the_composite_does():
    """
    Asserts that one step of the rim's flock under the draws the step's key
    gives, read in place of the key, moves each zig as the composite's own
    step does.
    """
    settings  = Settings()
    composite = Composite.from_settings(settings)
    plan      = settings.plan
    rim       = loads(Outputs().written[Outputs().parity])["flocks"]["rim"]["flock"]
    flock     = Flock(
        **{name: jnp.asarray(value, dtype="float32") for name, value in rim.items()}
    )
    drawn = asarray(uniform(seeded(plan.seed), (len(rim["forces"]),)), dtype=float)

    assert flown(composite, drawn, flock, plan)["stepped"] == flown(
        composite,
        None,
        flock,
        plan
    )["stepped"]


def test_an_edited_region_drifts_and_is_written_again(checkout: Checkout):
    """
    Asserts that a region edited by hand drifts and is written back from its
    record, after which the page no longer drifts.
    """
    edit(
        checkout,
        str(DATA),
        new = "| `file` | `edited.nc` |",
        old = "| `file` | `wrf_sample.nc` |"
    )

    assert Outputs(checkout=checkout).write() == [DATA]
    assert f"\n\n{tabled(Sample)}\n\n" in checkout.read(DATA)
    assert Outputs(checkout=checkout).drifted == []


def test_each_marker_naming_no_entry_is_listed_on_its_page(checkout: Checkout):
    """
    Asserts that a marker under a key the bibliography lacks is listed with
    its page and its line, on a page git would track though nothing has
    added it yet, and that the page's other citations still drift until
    written.
    """
    page = Path("docs/pages/notes.md")
    (
        checkout.root / page
    ).write_text("# Notes\n\nA study[^smith2020] beside[^cavagna2010].\n")
    outputs = Outputs(checkout=checkout)

    assert outputs.unknown == [
        Finding(
            file    = page,
            message = f"Line 3 of `{page}` cites `smith2020`, which names no entry in "
            "`docs/pages/references.bib`"
        )
    ]
    assert outputs.drifted == [page]


def test_each_region_is_written_from_its_record(checked: Checkout, subtests: Subtests):
    """
    Asserts that the Data page carries the plume dataset's credit and the
    fields `Sample`, `Crop`, `Ranges`, and `ParametricThreat` declare, and
    that every region of every page sits between its pair of markers as the
    render writes it, so the copies the repository holds have not drifted.
    """
    outputs = Outputs(checkout=checked)

    assert outputs.regions[DATA] == {
        "credits" : credited(Sample()),
        "crop"    : tabled(Crop),
        "ranges"  : tabled(Ranges),
        "sample"  : tabled(Sample),
        "threat"  : tabled(ParametricThreat)
    }
    assert not {DATA, IDENTITY, RULES, STILL_AIR_PAGE} & set(outputs.drifted)
    for page, regions in outputs.regions.items():
        for name, body in regions.items():
            with subtests.test(page=str(page), region=name):
                assert f"<!-- {name} -->\n\n{body}\n\n<!-- /{name} -->" in checked.read(
                    page
                )


def test_the_identity_page_lays_out_each_specimen_from_its_record(checked: Checkout):
    """
    Asserts that The Visual Identity carries the specimens of the shipped
    identity, each role of the palette before each chart series, each heat
    step from the lightest, each face beside its styles, each mark beside
    its files, and the tagline as a quotation.
    """
    identity = Identity.shipped()
    regions  = Outputs(checkout=checked).regions[IDENTITY]
    palette  = regions["palette"].splitlines()[2:]

    assert regions == specimens(identity)
    assert [row.split(" | ")[0].removeprefix("| ") for row in palette] == [
        "Critical", "Ground", "Ink", "Lead", "Warning",
        *(f"Chart {place}" for place in range(1, len(identity.palette.series) + 1))
    ]
    assert regions["heat"].splitlines()[2] == (
        f"| 1 | Kindleflame `{identity.palette.colors['kindleflame']}` |"
    )
    assert "| Bellefair | " in regions["faces"]
    assert "| Roman |" in regions["faces"]
    assert "| Roman and italic |" in regions["faces"]
    assert (
        f"| Small | `{identity.marks.small.light}` | `{identity.marks.small.dark}` |"
        in regions["marks"]
    )
    assert regions["tagline"] == f'> *"{identity.tagline.text}"*'


def test_the_kit_page_lays_out_each_piece_from_its_declaration(checked: Checkout):
    """
    Asserts that The Kit carries a row per piece declared in the clone, each
    import and machine backticked and a piece no machine covers marked as
    running on none.
    """
    declared = Piece.declared(checked.root)
    regions  = Outputs(checkout=checked).regions[KIT]
    table    = regions["pieces"]
    rows     = table.splitlines()[2:]

    assert regions == {"pieces": pieces(declared)}
    assert len(rows) == len(declared)
    assert "| Slider | `Slider` | `slider` | " in table
    assert "| The Gate | `onMotion`, `pause`, `paused`, `still` | None | " in table
    assert any(" | None | " in row for row in rows)


def test_the_parity_file_s_radio_flock_outnumbers_the_composite_s_table():
    """
    Asserts that the radio run of the parity file flies eight more drones
    than the composite's table holds, at a table other than the default.
    """
    settings = Settings(radio=Radio(slots=8))
    radio    = paired(Composite.from_settings(settings), settings.plan)["radio"]

    assert len(radio["flock"]["positions"]) == 16


def test_the_published_sweep_counts_the_seeds_behind_its_means(checked: Checkout):
    """
    Pins the launches and the two exceptions reported with this sweep,
    including the finite pilot readings behind each relaxation time.
    """
    sweep = StillAir.read(checked.root)
    assert sweep.launched == dict.fromkeys(sweep.sizes, 10)
    assert sweep.settings.pilot_seeds == 2
    assert sweep.settings.pilot_s == 120.0
    for run in sweep.runs.values():
        assert run.autocorrelation_seeds == run.rearrangement_seeds == 2
    exceptions = {("border_density", 10): 2, ("wave_speed_m_s", 10): 9}
    for name, flights in sweep.statistics.items():
        assert tuple(point.size for point in flights["flocking"]) == sweep.sizes
        for point in flights["flocking"]:
            assert point.seeds == exceptions.get((name, point.size), 10)
    assert "border density at 10 drones (2)" in sweep.seed_summary
    assert "turning wave speed at 10 drones (9)" in sweep.seed_summary


def test_the_render_writes_each_default_slot_and_the_plan_the_site_flies(
    checked: Checkout
):
    """
    Asserts that the composite's file holds the kind and the fields of each
    slot's default scaled to the plan, and the plan's fields a site flock
    reads, and that the copy the repository holds has not drifted.
    """
    outputs  = Outputs(checkout=checked)
    settings = Settings()
    written  = loads(outputs.written[outputs.composite])

    assert {slot: entry.pop(
        "kind"
    ) for slot, entry in written.items() if slot != "plan"} == {
        slot.name: type(getattr(settings, slot.name)).__name__ for slot in fields(
            Composite
        )
    }
    assert written["contact"] == {
        name: float(value)
        for name, value in asdict(Composite.from_settings(settings).contact).items()
    }
    assert written["roost"]["height_m"] is None
    assert written["plan"] == settings.plan.model_dump(
        include = set(written["plan"]),
        mode    = "json"
    )
    assert outputs.composite not in outputs.drifted


def test_the_render_writes_each_trial_s_conditions_by_slot(checked: Checkout):
    """
    Asserts that the trials' file holds what each condition of each trial
    sets, by slot, so the charts place each mean where the trial flew it,
    and that the copy the repository holds has not drifted.
    """
    outputs = Outputs(checkout=checked)

    assert loads(outputs.written[outputs.trials]) == {
        trial.slot: trial.conditions for trial in Trial.listed()
    }
    assert loads(outputs.written[outputs.trials])["coupling"] == {
        "dense"  : {"spacing_m": 10.0},
        "middle" : {"spacing_m": 15.0},
        "sparse" : {"spacing_m": 25.0}
    }
    assert outputs.trials not in outputs.drifted


def test_the_render_writes_one_step_of_three_small_flocks_and_a_run_of_the_radio(
    checked: Checkout
):
    """
    Asserts that the parity file holds a flock of twelve astride the rim
    of the roost's disk and the top of its band and two on its center,
    each commanding off its velocity and off the cruise speed with one
    pair inside the cohesion's hard sphere, the center's resting drones
    starting a zig toward their zigging neighbors' side where their draw
    is zero and the last flock's radio delay outlasting the zig's reaction
    and cue, beside a run of the radio in which each drone's table holds
    `Radio.slots` of the senders in range as it opens, or every one where
    fewer are, some drone hearing more senders than its table holds, and
    the last drone, which no drone holds as it opens, held by a drone by
    the last packet, a run over a crossing flock whose tables turn over
    and whose third drone sits on its second, a curve over drones with one
    coincident pair, and that the copy the repository holds has not drifted.
    """
    outputs   = Outputs(checkout=checked)
    settings  = Settings()
    composite = Composite.from_settings(settings)
    zig       = composite.noise
    paired    = loads(outputs.written[outputs.parity])
    flocks    = {
        name: {part: asarray(value) for part, value in flock["flock"].items()}
        | {
            "draws"   : asarray(flock["draws"]),
            "stepped" : asarray(flock["stepped"]["forces"])
        }
        for name, flock in paired["flocks"].items()
    }
    rim      = flocks["rim"]
    roost    = flocks["roost"]
    outward  = linalg.norm(rim["positions"][:, :2] - composite.roost.center_m, axis=-1)
    over     = rim["positions"][:, 2] - composite.roost.height_m
    apart    = linalg.norm(rim["positions"][:, None] - rim["positions"], axis=-1)
    resting  = (roost["forces"][:, 0] == 0) & (roost["draws"] == 0)
    radio    = paired["radio"]
    crossing = paired["crossing"]
    curve    = paired["curve"]
    sent     = asarray(radio["flock"]["positions"])
    within   = (
        linalg.norm(sent[:, None] - sent, axis=-1) <= composite.radio.range_m
    ).sum(1) - 1

    assert outward.min() < composite.roost.radius_m < outward.max()
    assert over.min() < composite.roost.band_m / 2 < over.max()
    assert (rim["commands"] != rim["velocities"]).all()
    assert (
        abs(linalg.norm(rim["commands"], axis=-1) - settings.plan.cruise_m_s) > 1
    ).all()
    assert apart[apart > 0].min() < composite.cohesion.sphere_m
    assert (roost["stepped"][resting, 0] > zig.refractory_s).all()
    assert (roost["stepped"][resting, 1] == -1).any()
    assert paired["flocks"]["late"]["delay_s"] > zig.reaction_s + zig.cue_s
    assert (within > Radio.slots).any()
    assert list(map(len, radio["held"][0])) == minimum(within, Radio.slots).tolist()
    assert not any(len(sent) - 1 in row for row in radio["held"][0])
    assert any(len(sent) - 1 in row for row in radio["held"][-1])
    assert (
        len(radio["packets"])
        == len(radio["draws"])
        == len(radio["held"])
        == len(radio["positions"])
    )
    assert crossing["held"][0] != crossing["held"][-1]
    assert crossing["flock"]["positions"][1] == crossing["flock"]["positions"][2]
    assert curve["points"][1] == curve["points"][2]
    assert sorted(curve["order"]) == list(range(len(curve["points"])))
    assert outputs.parity not in outputs.drifted


def test_the_render_writes_the_credit_the_site_draws(checkout: Checkout):
    """
    Asserts that the credit's file holds the dataset's title, its creators'
    surnames, its year, its license, and the count of the sample's
    snapshots, and that neither its copy nor the Data page's has drifted,
    so a change to the record's credit or license fails here until both are
    rendered again.
    """
    outputs, sample = Outputs(checkout=checkout), Sample()

    assert loads(outputs.written[outputs.credit]) == {
        "license"   : sample.license.name,
        "snapshots" : len(sample.times_s),
        "title"     : sample.dataset.title,
        "year"      : sample.dataset.year,
        "surnames"  : ["Moisseeva", "Stull"]
    }
    assert not {DATA, outputs.credit} & set(outputs.drifted)


def test_the_render_writes_the_crop_beside_the_shape_of_the_sample():
    """
    Asserts that the crop's file holds the record's heights and the sample's
    length and snapshot times, so the sketch and the record read one crop.
    """
    outputs = Outputs()

    assert loads(outputs.written[outputs.crop]) == {
        "floor_m"   : Crop().floor_m,
        "length_m"  : Sample().length_m,
        "levels"    : Crop().levels,
        "spacing_m" : Crop().spacing_m,
        "times_s"   : list(Sample().times_s)
    }


def test_the_render_writes_the_identity_as_json():
    """
    Asserts that the identity file holds the identity as `Identity.shipped`
    reads it, so the site reads the very records the chart theme does.
    """
    outputs = Outputs()

    assert loads(outputs.written[outputs.identity]) == Identity.shipped().model_dump(
        mode = "json"
    )


def test_the_render_writes_the_threat_beside_the_constants_of_its_air():
    """
    Asserts that the threat's file holds the default record and the
    constants the dataset's air is worked out from, so the drawing and the
    dataset read one front.
    """
    outputs = Outputs()

    assert loads(outputs.written[outputs.threat]) == {
        "base_k"               : BASE_K,
        "gravity_m_s2"         : GRAVITY_M_S2,
        "heat_capacity_j_kg_k" : HEAT_CAPACITY_J_KG_K
    } | ParametricThreat().model_dump()


def test_the_rules_page_tables_each_slot_s_default_beside_its_candidates(
    checked: Checkout
):
    """
    Asserts that The Interaction Rules carries the fields of the plan, the
    contact, the plant, the radio, and the roost, and for each open slot
    those of its default and then each candidate, every field named after
    its component.
    """
    regions = Outputs(checkout=checked).regions[RULES]
    rows    = regions["cohesion"].splitlines()[2:]

    assert regions["contact"] == tabled(HardSphere)
    assert regions["plan"] == tabled(Plan, Plan().model_dump())
    assert regions["plant"] == tabled(Plant)
    assert regions["radio"] == tabled(Radio)
    assert regions["roost"] == tabled(Home, {"height_m": Plan().height_m})
    assert set(regions) == {
        "contact",
        "plan",
        "plant",
        "radio",
        "roost",
        *(trial.slot for trial in Trial.listed())
    }
    assert [row.split("`")[1].partition(".")[0] for row in rows] == [
        *["centered"] * 3,
        "centroid",
        *["elastic"] * 2,
        *["fitted"] * 4,
        *["projection"] * 5
    ]
    assert [
        row.split("`")[1].partition(".")[0]
        for row in regions["speed"].splitlines()[2:]
    ] == [*["cruise"] * 3, *["marginal"] * 3]
