"""The bot's rate limit: plain arithmetic over timestamps, no Telegram, no database."""

from homeops.bot.app import RateLimit


def test_a_burst_is_cut_at_the_limit_and_frees_up_after_the_window() -> None:
    rate = RateLimit(limit=3, window=60)

    assert [rate.allow(1, now=t) for t in (0, 1, 2, 3)] == [True, True, True, False]
    assert rate.allow(2, now=3)  # each person has their own count
    assert not rate.allow(1, now=59.9)
    assert rate.allow(1, now=60)  # the first message left the window


def test_a_burst_gets_one_warning_until_a_message_goes_through_again() -> None:
    rate = RateLimit(limit=1, window=60)
    rate.allow(1, now=0)

    assert not rate.allow(1, now=1) and rate.warn(1)
    assert not rate.allow(1, now=2) and not rate.warn(1)
    assert rate.allow(1, now=61)
    assert not rate.allow(1, now=62) and rate.warn(1)
