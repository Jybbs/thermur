"""
Pins where the settings read each value from, meaning the order of a value
passed in, a `THERMUR_` variable, and the `[tool.thermur]` table of the
installed clone, and what the model refuses, over a stand-in field and the
coupling slot, beside the fire data's settings each source sets.
"""

from common.declarations import PACKAGED
from common.edits        import append, edit, hold
from common.settings     import Tuned
from pathlib             import Path
from pydantic            import ValidationError
from pytest              import MonkeyPatch, TempPathFactory, fixture, mark, param, raises

from thermur.controller.components import Constant
from thermur.repo.checkout         import Checkout

TABLE = """
[tool.thermur]
radius_m = 7.0

[tool.thermur.coupling]
coupling_per_s = 2.5
"""


pytestmark = mark.reads(*PACKAGED)


@fixture
def installed(checkout: Checkout, monkeypatch: MonkeyPatch) -> Checkout:
    """
    Stands the copy `checkout` makes in for the clone the package was
    installed from, holding a `[tool.thermur]` table that sets the stand-in
    field and the coupling slot.
    """
    append(checkout, "pyproject.toml", TABLE)
    monkeypatch.setattr(Checkout, "installed", classmethod(lambda _: checkout))

    return checkout


@mark.parametrize(
    ("variables", "passed", "radius_m"),
    [
        param({"RADIUS_M": "1"}, {}, 7.0, id="bare"),
        param({"THERMUR_RADIUS_M": "3"}, {}, 3.0, id="prefixed"),
        param({"RADIUS_M": "1", "THERMUR_RADIUS_M": "3"}, {}, 3.0, id="both"),
        param({"THERMUR_RADIUS_M": "3"}, {"radius_m": 2.0}, 2.0, id="passed-in")
    ]
)
def test_the_sources_set_a_field_in_order_and_a_bare_variable_sets_nothing(
    installed   : Checkout,
    monkeypatch : MonkeyPatch,
    passed      : dict[str, float],
    radius_m    : float,
    variables   : dict[str, str]
):
    """
    Asserts that a value passed in beats a variable naming the field behind
    `THERMUR_`, which beats the table, and that the same name without the
    prefix sets nothing, whether or not the prefixed one is set beside it.
    """
    for name, setting in variables.items():
        monkeypatch.setenv(name, setting)

    assert Tuned(**passed).radius_m == radius_m


def test_a_changed_plan_keeps_the_configured_disk_and_refills_at_a_new_speed(
    installed: Checkout
):
    """
    Asserts that a resized launch keeps its reach over a smaller disk and
    that changing the cruise speed lets the settings refill that reach.
    """
    roost  = {"radius_m": 500.0}
    sized  = Tuned(roost=roost).plan.changed(drones=2000)
    faster = Tuned(
        plan  = sized.changed(cruise_m_s=15.0),
        roost = roost,
        speed = {"cruise_m_s": 15.0}
    )
    assert sized.reach_m == 460.0
    assert faster.plan.reach_m == 410.0


def test_a_component_outside_its_bound_fails(installed: Checkout):
    """
    Asserts that a component's parameter beyond the bound its field declares
    fails validation at that parameter.
    """
    with raises(ValidationError) as error:
        Tuned(coupling={"coupling_per_s": -1})

    assert [detail["loc"] for detail in error.value.errors()] == [
        ("coupling", "coupling_per_s")
    ]


@mark.parametrize(
    ("plan", "slots"),
    [
        param({}, 7, id="at-the-neighbors"),
        param({"neighbors": 3}, 3, id="fewer-neighbors")
    ]
)
def test_a_radio_table_holding_the_plan_s_neighbors_holds(
    installed : Checkout,
    plan      : dict[str, int],
    slots     : int
):
    """
    Asserts that a radio whose table holds as many senders as a drone has
    neighbors passes validation, at the default count and below it.
    """
    assert Tuned(plan=plan, radio={"slots": slots}).radio.slots == slots


def test_a_key_no_field_declares_fails(installed: Checkout):
    """
    Asserts that a `[tool.thermur]` key no field declares fails validation
    at that key, so a misspelled setting stops the run.
    """
    edit(installed, "pyproject.toml", new="radius = 3.0\nradius_m", old="radius_m")

    with raises(ValidationError) as error:
        Tuned()

    assert [(detail["loc"], detail["type"]) for detail in error.value.errors()] == [
        (("radius",), "extra_forbidden")
    ]


def test_a_radio_table_smaller_than_the_plan_s_neighbors_fails(installed: Checkout):
    """
    Asserts that a radio whose table holds fewer senders than a drone has
    neighbors fails validation.
    """
    with raises(ValidationError, match="A table of 6 senders holds too few for 7"):
        Tuned(radio={"slots": 6})


@mark.parametrize(
    ("settings", "reach_m"),
    [
        param({}, 960.0, id="default"),
        param({"roost": {"radius_m": 500.0}}, 460.0, id="smaller-disk"),
        param(
            {
                "plan"  : {"cruise_m_s": 15.0},
                "roost" : {"radius_m": 500.0},
                "speed" : {"cruise_m_s": 15.0}
            },
            500.0 - 2 * 15.0**2 / 5.0,
            id = "cruise-and-disk"
        ),
        param(
            {"plan": {"reach_m": 300.0}, "roost": {"radius_m": 500.0}},
            300.0,
            id = "given"
        ),
        param(
            {"plan": {"reach_m": 960.0}, "roost": {"radius_m": 1500.0}},
            960.0,
            id = "given-at-the-default"
        )
    ]
)
def test_the_plan_reaches_the_roost_s_disk_less_its_turning_distance(
    installed : Checkout,
    reach_m   : float,
    settings  : dict[str, object]
):
    """
    Asserts that a plan leaving `reach_m` unset reaches the settings' roost
    disk's radius less the turning distance, 960 m at the defaults, and that
    a `reach_m` the plan is given holds.
    """
    assert Tuned(**settings).plan.reach_m == reach_m


@mark.parametrize(
    "speed",
    [
        param({"relaxation_s": 1e-3}, id="stable"),
        param({"fixed": True, "relaxation_s": 1e-4}, id="fixed")
    ]
)
def test_a_speed_slot_inside_the_step_s_bound_or_a_fixed_speed_holds(
    installed : Checkout,
    speed     : dict[str, object]
):
    """
    Asserts that a speed slot stable under the step, or one holding the
    speed fixed, which leaves the stiffness unread, passes validation.
    """
    assert Tuned(speed=speed).speed.relaxation_s == speed["relaxation_s"]


def test_a_speed_slot_cruising_at_the_plan_s_speed_holds(installed: Checkout):
    """
    Asserts that a speed slot and a plan set to one cruise speed together
    pass validation.
    """
    tuned = Tuned(plan={"cruise_m_s": 12.0}, speed={"cruise_m_s": 12.0})

    assert tuned.speed.cruise_m_s == tuned.plan.cruise_m_s == 12.0


def test_a_speed_slot_cruising_off_the_plan_s_speed_fails(installed: Checkout):
    """
    Asserts that a speed slot whose cruise speed differs from the speed the
    plan launches at fails validation in a flight whose speed is left free.
    """
    with raises(ValidationError, match="cruises at 12 m/s, where the plan launches"):
        Tuned(speed={"cruise_m_s": 12.0})


def test_a_speed_slot_too_stiff_for_the_step_fails(installed: Checkout):
    """
    Asserts that a speed slot whose stiffness at some speed of the range the
    plan names, times the step, exceeds two fails validation.
    """
    with raises(ValidationError, match="exceeds two within 6.9 to 15.2 m/s"):
        Tuned(speed={"relaxation_s": 1e-4})


@mark.parametrize(
    ("variable", "value", "field", "expected"),
    [
        param(
            "THERMUR_COUPLING",
            '{"coupling_per_s": 4}',
            "coupling",
            Constant(coupling_per_s=4.0),
            id = "component-as-json"
        ),
        param(
            "THERMUR_SIMULATION",
            "data/samples/wrf_sample.nc",
            "simulation",
            Path("data/samples/wrf_sample.nc"),
            id = "simulation"
        )
    ]
)
def test_a_variable_sets_its_field_over_the_table(
    expected    : object,
    field       : str,
    installed   : Checkout,
    monkeypatch : MonkeyPatch,
    value       : str,
    variable    : str
):
    """
    Asserts that a prefixed variable sets its field over the table, a JSON
    object setting a component over the slot the table sets, and a path
    setting the simulation the table names none of.
    """
    monkeypatch.setenv(variable, value)

    assert getattr(Tuned(), field) == expected


def test_the_holds_table_sets_no_field_and_fails_nothing(installed: Checkout):
    """
    Asserts that the `[tool.thermur.holds]` table `lock:lift` reads reaches
    no field, so a recorded hold leaves the settings as the rest of the
    table sets them.
    """
    hold(installed, {"radius_m": "Gone"})

    assert Tuned().radius_m == 7.0


def test_the_settings_are_frozen(installed: Checkout):
    """
    Asserts that a field cannot be set once the settings are built, so one
    node cannot move a value another node has read.
    """
    with raises(ValidationError):
        Tuned().radius_m = 2.0


def test_the_table_is_read_from_the_installed_clone(
    installed        : Checkout,
    monkeypatch      : MonkeyPatch,
    tmp_path_factory : TempPathFactory
):
    """
    Asserts that the table comes from the clone the package was installed
    from, whatever `pyproject.toml` the working directory holds.
    """
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    (elsewhere / "pyproject.toml").write_text("[tool.thermur]\nradius_m = 99.0\n")
    monkeypatch.chdir(elsewhere)

    assert Tuned().radius_m == 7.0


def test_the_table_sets_a_field_and_a_component(installed: Checkout):
    """
    Asserts that the table sets the stand-in field and the coupling slot,
    which reads back as the component's own `Module` type.
    """
    settings = Tuned()

    assert (settings.radius_m, settings.coupling) == (7.0, Constant(coupling_per_s=2.5))
    assert type(settings.coupling) is Constant


def test_the_table_sets_the_simulation_the_crop_and_the_threat(installed: Checkout):
    """
    Asserts that the table names the simulation as a path relative to the
    clone and sets the crop's fields and the threat's grid in tables of
    their own, as the Data page sets them out.
    """
    edit(
        installed,
        "pyproject.toml",
        new = 'simulation = "data/samples/wrf_sample.nc"\nradius_m',
        old = "radius_m"
    )
    append(installed, "pyproject.toml", "\n[tool.thermur.crop]\nfloor_m = 40.0\n")
    append(installed, "pyproject.toml", "\n[tool.thermur.threat.grid]\ncolumns = 60\n")

    settings = Tuned()

    assert settings.simulation == Path("data/samples/wrf_sample.nc")
    assert (settings.crop.floor_m, settings.threat.grid.columns) == (40.0, 60)


def test_without_a_table_each_field_keeps_its_default(installed: Checkout):
    """
    Asserts that a clone whose `pyproject.toml` holds no `[tool.thermur]`
    table leaves every field on the default it declares.
    """
    edit(installed, "pyproject.toml", new="", old=TABLE)

    assert Tuned() == Tuned(coupling=Constant(), radius_m=5.0)
