"""
Pins `Norm` and `Norms`, meaning the norms `norms.toml` declares, the bounds
a norm holds a statistic to, how far it reads a value from its figure, and
the spreads it refuses.
"""

from numpy.testing import assert_allclose
from pydantic      import ValidationError
from pytest        import mark, param, raises
from xarray        import DataArray

from thermur.metrics.norms import Norm, Norms, Spread


def test_the_shipped_norms_hold_each_measurement_the_still_air_page_cites():
    """
    Asserts that the shipped table declares a norm for each statistic the
    still-air page sets beside one, each naming the study's DOI.
    """
    norms = Norms.shipped()

    assert set(norms.root) == {
        "anisotropy_rank", "aspect_ratio", "border_density",
        "middle_aspect_ratio", "polarization", "spacing_m",
        "speed_by_size", "speed_correlation_ratio", "wave_speed_m_s"
    }
    assert norms["anisotropy_rank"] == Norm(
        doi    = "10.1073/pnas.0711437105",
        figure = 6.5,
        flocks = 10,
        kind   = Spread.ERROR,
        spread = 0.9,
        system = "starlings",
        unit   = ""
    )
    assert norms["polarization"] == Norm(
        doi    = "10.1073/pnas.1005766107",
        figure = 0.96,
        flocks = 24,
        kind   = Spread.DEVIATION,
        spread = 0.03,
        system = "starlings",
        unit   = ""
    )
    assert all(norm.doi.startswith("10.") for norm in norms.root.values())


@mark.parametrize(
    ("statistic", "value", "held"),
    [
        param("polarization", 0.93, True, id="at-the-spread"),
        param("polarization", 0.92, False, id="past-the-spread"),
        param("border_density", 1.01, True, id="past-the-bound"),
        param("border_density", 1.0, False, id="at-the-bound"),
        param("speed_correlation_ratio", 0.36, True, id="at-the-figure")
    ]
)
def test_a_norm_holds_a_value_within_its_spread_or_past_its_bound(
    statistic : str,
    value     : float,
    held      : bool
):
    """
    Asserts that a norm holds a value within its spread about its figure,
    a norm stating only a lower bound holds a value past it, and a norm
    stating no spread holds its figure alone.
    """
    assert Norms.shipped()[statistic].holds(value) is held


@mark.parametrize(
    ("statistic", "value", "expected"),
    [
        param("polarization", 0.9, 0.06, id="below-the-figure"),
        param("polarization", 0.96, 0.0, id="at-the-figure"),
        param("polarization", 1.0, 0.04, id="above-the-figure"),
        param("border_density", 0.8, 0.2, id="short-of-the-bound"),
        param("border_density", 1.0, 0.0, id="at-the-bound"),
        param("border_density", 1.4, 0.0, id="past-the-bound")
    ]
)
def test_a_norm_measures_how_far_a_value_sits_from_its_figure(
    expected  : float,
    statistic : str,
    value     : float
):
    """
    Asserts that a norm reads a value's distance from its figure on either
    side, and a norm stating only a lower bound reads the shortfall of a
    value below it and none at or past it.
    """
    assert_allclose(
        Norms.shipped()[statistic].departure(DataArray(value)),
        expected,
        atol = 1e-12
    )


@mark.parametrize(
    "changes",
    [
        param({"spread": 0.1}, id="no-kind"),
        param({"kind": Spread.ERROR}, id="no-spread")
    ]
)
def test_a_norm_setting_its_spread_or_its_kind_alone_is_refused(
    changes: dict[str, object]
):
    """
    Asserts that a norm setting `spread` without `kind`, or `kind` without
    `spread`, fails validation.
    """
    with raises(ValidationError, match="sets `spread` and `kind` together"):
        Norm(doi="10.1/x", figure=1.0, system="drones", unit="", **changes)
