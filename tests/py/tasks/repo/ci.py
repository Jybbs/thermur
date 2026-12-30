"""
Pins the commands `repo:ci` runs, meaning `mise doctor project` first
and then one `mise run --continue-on-error --force` of every task the
pull-request rows run, and the status it exits with when the doctor or a
row fails.
"""

from collections.abc     import Callable
from common.declarations import RENDERED
from common.stand_ins    import StandIn
from pytest              import MonkeyPatch, mark, param, raises
from types               import ModuleType

from thermur.repo.checkout import Checkout

pytestmark = mark.reads(*RENDERED)


@mark.parametrize(
    ("doctor", "rows", "status", "ran"),
    [
        param(0, 0, 0, True, id="passing"),
        param(0, 3, 3, True, id="failing-row"),
        param(4, 0, 4, False, id="failing-doctor")
    ]
)
def test_the_rows_run_once_the_doctor_passes(
    checkout    : Checkout,
    doctor      : int,
    load_task   : Callable[[str], ModuleType],
    monkeypatch : MonkeyPatch,
    ran         : bool,
    rows        : int,
    stand_in    : Callable[[str, str], StandIn],
    status      : int
):
    """
    Asserts that the task runs `mise doctor project`, stops with its status
    where it fails, and otherwise runs every row's task but `py:combine` in
    one `mise run` under `--continue-on-error` and `--force`, exiting with
    that run's status.
    """
    monkeypatch.chdir(checkout.root)
    mise = stand_in("mise", f'[ "$1" = doctor ] && exit {doctor}\nexit {rows}')

    with raises(SystemExit) as exited:
        load_task(".mise/tasks/repo/ci.py").main()

    tasks = " ::: ".join(row for row in checkout.rows if row != "py:combine")
    assert exited.value.code == status
    assert mise.commands == [
        "mise doctor project",
        *[f"mise run --continue-on-error --force {tasks}"] * ran
    ]


def test_no_run_combines_the_data_of_domains_it_never_wrote(
    checkout    : Checkout,
    load_task   : Callable[[str], ModuleType],
    monkeypatch : MonkeyPatch,
    stand_in    : Callable[[str, str], StandIn]
):
    """
    Asserts that the task runs `py:coverage` with no domain and leaves out
    `py:combine`, which a row runs and which fails where no domain wrote
    data.
    """
    monkeypatch.chdir(checkout.root)
    mise = stand_in("mise", "exit 0")

    with raises(SystemExit):
        load_task(".mise/tasks/repo/ci.py").main()

    assert mise.commands[0] == "mise doctor project"
    ran = mise.commands[-1].split()
    assert "py:combine" in checkout.rows
    assert "py:combine" not in ran
    assert "py:coverage" in ran
    assert not any(word.startswith("--domain") for word in ran)
