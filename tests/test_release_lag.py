"""Release-lag rules: documents are stamped when they became public, not when they were written or dated.

Regression tests for two leaks found by the 2026-12-20 timestamp audit:
- FOMC minutes were stamped at the meeting date in their URL, about three weeks before release.
- arXiv papers were stamped at v1 submission, 0.5-4 days before the public announcement (and the returned abstract is
  the latest version's, so the stamp must follow the latest version).
"""

from __future__ import annotations

from datetime import datetime, timezone

from chronicle.build.connectors.arxiv import announcement_utc
from chronicle.build.connectors.fomc import _LAGGED_RE, minutes_release_date


def _utc(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


CALENDAR_SNIPPET = """
<div class="fomc-meeting__minutes"> <strong>Minutes:</strong><br>
<a href="/monetarypolicy/files/fomcminutes20240131.pdf">PDF</a> |
<a href="/monetarypolicy/fomcminutes20240131.htm">HTML</a> <br> (Released February 21, 2024) </div>
<div class="fomc-meeting__minutes"> <strong>Minutes:</strong><br>
<a href="/monetarypolicy/fomcminutes20240320.htm">HTML</a> <br> (Released April 10, 2024) </div>
"""

HISTORICAL_1995_SNIPPET = """
<p><a href="/fomc/19941220default.htm">Statement</a></p>
<p><a href="/fomc/MINUTES/1994/19941220min.htm">Minutes</a> (Released February 3, 1995)</p>
<p><a href="/fomc/19950201default.htm">Statement</a></p>
<p><a href="/fomc/MINUTES/1995/19950201min.htm">Minutes</a> (Released March 31, 1995)</p>
"""

HISTORICAL_2015_SNIPPET = """
<p> Minutes (Released February 18, 2015):<br> <a href="/monetarypolicy/fomcminutes20150128.htm">HTML</a> |
<a href="/monetarypolicy/files/fomcminutes20150128.pdf">PDF</a> </p>
"""


def test_fomc_minutes_use_release_date_from_calendar():
    rel, basis = minutes_release_date(CALENDAR_SNIPPET, "/monetarypolicy/fomcminutes20240131.htm", datetime(2024, 1, 31))
    assert rel == datetime(2024, 2, 21) and basis == "index-released"
    rel, _ = minutes_release_date(CALENDAR_SNIPPET, "/monetarypolicy/fomcminutes20240320.htm", datetime(2024, 3, 20))
    assert rel == datetime(2024, 4, 10)


def test_fomc_minutes_pre_2005_pick_own_release_not_neighbour():
    # The previous meeting's minutes were released Feb 3 1995, two days after the Feb 1 meeting: a "first release
    # after the meeting" rule would pick it. The nearest plausible phrase is the right one.
    rel, _ = minutes_release_date(HISTORICAL_1995_SNIPPET, "/fomc/MINUTES/1995/19950201min.htm", datetime(1995, 2, 1))
    assert rel == datetime(1995, 3, 31)


def test_fomc_minutes_release_before_link():
    rel, _ = minutes_release_date(HISTORICAL_2015_SNIPPET, "/monetarypolicy/fomcminutes20150128.htm", datetime(2015, 1, 28))
    assert rel == datetime(2015, 2, 18)


def test_fomc_minutes_fallback_is_conservative():
    rel, basis = minutes_release_date("<p>no dates here</p>", "/x/fomcminutes20230201.htm", datetime(2023, 2, 1))
    assert basis.startswith("fallback") and (rel - datetime(2023, 2, 1)).days >= 21
    rel, _ = minutes_release_date("", "/fomc/MINUTES/1999/19990202min.htm", datetime(1999, 2, 2))
    assert (rel - datetime(1999, 2, 2)).days >= 60


def test_fomc_skips_multi_year_lagged_material():
    for href in (
        "/monetarypolicy/2015-fomc-memos.htm",
        "/monetarypolicy/files/FOMC20150128tealbooka20150121.pdf",
        "/monetarypolicy/files/FOMC20150128meeting.pdf",
        "/monetarypolicy/files/fomc19950201bluebook19950127.pdf",
    ):
        assert _LAGGED_RE.search(href), href
    for href in ("/monetarypolicy/fomcminutes20150128.htm", "/newsevents/pressreleases/monetary20150128a.htm"):
        assert not _LAGGED_RE.search(href), href


def test_arxiv_announcement_schedule():
    cases = {
        # Monday 13:00 EST, before the 14:00 deadline -> Monday 20:00 EST = 01:00Z Tuesday
        "2024-03-04T18:00:00Z": "2024-03-05T01:00:00Z",
        # Monday 14:30 EST, after the deadline -> Tuesday 20:00 EST
        "2024-03-04T19:30:00Z": "2024-03-06T01:00:00Z",
        # Friday 13:00 EST -> Sunday 20:00 EST
        "2024-03-08T18:00:00Z": "2024-03-11T00:00:00Z",
        # Friday 15:00 EST -> Monday deadline -> Monday 20:00 EDT (DST began 2024-03-10)
        "2024-03-08T20:00:00Z": "2024-03-12T00:00:00Z",
        # Saturday -> Monday 20:00 EDT
        "2024-03-09T12:00:00Z": "2024-03-12T00:00:00Z",
    }
    for sub, want in cases.items():
        assert announcement_utc(_utc(sub)) == _utc(want), sub


def test_arxiv_never_public_before_submission_and_skips_holidays():
    sub = _utc("2024-12-24T15:00:00Z")  # Tuesday 10:00 EST, inside the year-end closure window
    ann = announcement_utc(sub)
    assert ann > sub
    assert ann == _utc("2025-01-03T01:00:00Z")  # Thursday 2025-01-02 20:00 EST
    thanksgiving = announcement_utc(_utc("2024-11-28T15:00:00Z"))  # Thursday 2024-11-28 is Thanksgiving
    assert thanksgiving.astimezone(timezone.utc) > _utc("2024-11-29T01:00:00Z")


def test_local_bulk_dates_keep_their_precision():
    from chronicle.build.connectors.local_bulk import local_timestamp
    from chronicle.build.temporal import compute_available_after_epoch

    assert local_timestamp("2024-12-31", 2024) == ("2024-12-31T00:00:00Z", "day")
    assert local_timestamp("2024-03", 2024) == ("2024-03-01T00:00:00Z", "month")
    assert local_timestamp("2024", 2024) == ("2024-01-01T00:00:00Z", "year")
    assert local_timestamp("2024-05-06T07:08:09Z", 2024) == ("2024-05-06T07:08:09Z", "second")
    # A local-time stamp without a zone cannot be trusted to the second: fall back to its day.
    assert local_timestamp("2024-05-06T07:08:09", 2024) == ("2024-05-06T00:00:00Z", "day")
    ts, prec = local_timestamp("2024-12-31", 2024)
    assert compute_available_after_epoch(ts, 2024, prec) == compute_available_after_epoch("2024-12-31T23:59:59Z", 2024)
