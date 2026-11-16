from datetime import date

import pytest

from homeops.tools.chores import ChoreView, format_chores, format_due, format_every

TODAY = date(2026, 11, 16)


@pytest.mark.parametrize(
    ("days", "said"),
    [
        (1, "cada día"),
        (3, "cada 3 días"),
        (7, "cada semana"),
        (14, "cada 2 semanas"),
        (30, "cada mes"),
        (90, "cada 3 meses"),
        (365, "cada año"),
        (730, "cada 2 años"),
        (10, "cada 10 días"),
    ],
)
def test_the_interval_reads_back_as_the_user_said_it(days: int, said: str) -> None:
    assert format_every(days) == said


def view(days_left: int) -> ChoreView:
    due = date.fromordinal(TODAY.toordinal() + days_left)
    return ChoreView(name="Limpiar la nevera", every_days=30, next_due=due, days_left=days_left)


@pytest.mark.parametrize(
    ("days_left", "said"),
    [(-4, "tocaba el 12/11"), (0, "toca hoy"), (1, "toca mañana"), (10, "toca el 26/11")],
)
def test_when_it_is_due(days_left: int, said: str) -> None:
    assert format_due(view(days_left)) == said


def test_the_list() -> None:
    assert format_chores([view(0)]) == (
        "🔧 Tareas de casa:\n• Limpiar la nevera — cada mes · toca hoy"
    )
    assert format_chores([]) == "🔧 No hay tareas de casa guardadas."
