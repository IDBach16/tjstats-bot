"""Daily nasty-pitch clip: one pitcher, one pitch, the video, the metrics.

Posted twice a day. 18:00 UTC (1 PM ET) sits between the noon
pitching-analysis post and the 2 PM hitter card. 01:00 UTC (8 PM ET) is the
evening clip; nothing else runs overnight. The caption is the short
PitchingNinja shape — name, velocity, pitch — plus one compact line of the
pitch's own Statcast numbers.

Where the numbers and the clip come from
----------------------------------------
Baseball Savant's season pitcher board (public CSV, no key) supplies the
pool: every pitcher with a real sample. The MLB Stats API game log picks
games, and that game's play-by-play has, on each pitch, the velocity,
induced vertical break, horizontal break, spin rate, and the ``playId``.
Baseball Savant hosts the matching clip at ``sporty-videos?playId=``.

A full-season pitch-level Statcast pull is the wrong tool here. The search
ignores a pitcher filter and caps at 25,000 rows, so one request is a
league-wide dump with no video id. One game's play-by-play is ~400 KB and
already joins the metrics to the clip.

Which season
------------
December 2026 is the offseason, so the pool is the 2026 season that ended
in September. The year is not the pinned ``MLB_SEASON`` constant: that pin
is deliberate for the season cards and does not roll forward. This post
asks a different question — "the season that was just played, or the one
being played now":

  * before March 20, the previous calendar year (Jan 2027 -> 2026)
  * from March 20 on, this calendar year, once Savant has a usable board
  * opening weeks, before that board fills up, pitchers taken from games
    in the last 10 days
  * a year that has not started yet falls back to the year before it

So the first final game of 2027 does not by itself flip the post onto an
empty leaderboard, and a completed 2026 board is what December uses.

Which pitch
-----------
The pitcher is random among qualified arms this generator has not already
featured (and not featured by anything else in the last few days). The same
pitcher is not posted twice on the same Eastern Time day, including when
the pool finally wraps. The pitch is not random. It has to clear a bar for
its type — velocity, carry, drop, arm-side run, or glove-side sweep — and
among those, a swing-and-miss outranks a harder pitch that was taken for a
ball. Average 93 mph fastballs do not clear the fastball bar, which is the
point.

A pitch that was already posted is never posted again. The id is the Stats
API ``playId`` (the sporty-videos source id), and ``game_pk`` plus that id
when the row has both. Both live in ``data/post_history.json`` on the
pitch_clip row. The chosen pitch is claimed in that file before the tweet
goes out, under a file lock, so the evening run and any overlapping run
see it.
"""

from __future__ import annotations

import io
import logging
import os
import random
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from .base import ContentGenerator, PostContent
from ..config import MLB_API_BASE
from ..video_clips import download_play_clip

log = logging.getLogger(__name__)

_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; TJStatsBot/1.0)"}

# How many arms to open a game log for before giving up on the day, and how
# many of each pitcher's games to read. A qualified start has a standout
# pitch in the first game almost every time; the caps are for the soft
# outing and the missing video, not the happy path.
MAX_PITCHERS = 8
MAX_GAMES = 3
MAX_VIDEOS_PER_GAME = 3

# Posts, across every generator, that count as "just featured". At five
# posts a day (summary, noon analysis, hitter card, two clips) this is
# about five days, long enough that the morning pitching summary and either
# clip are not the same arm.
RECENT_POSTS = 25

# The two clip times are fixed to EST (UTC-5), same as the rest of the
# schedule. "Today" for "not the same pitcher twice" follows the clock the
# posts are aimed at, so the 1 PM ET clip and the 8 PM ET clip (01:00 UTC
# the next date) count as one day.
_ET = ZoneInfo("America/New_York")

# Savant's `min=` is a batters-faced floor, and min=250 returns an empty
# file. min=50 is the widest board that still comes back. The pitch floor
# is applied afterwards, where an early-season board can use a lower one.
_BOARD_URL = "https://baseballsavant.mlb.com/leaderboard/custom"

PITCH_SHORT = {
    "FF": "4-Seam",
    "FA": "4-Seam",
    "SI": "Sinker",
    "FT": "Sinker",
    "FC": "Cutter",
    "SL": "Slider",
    "ST": "Sweeper",
    "SV": "Sweeper",
    "CU": "Curveball",
    "KC": "Knuckle Curve",
    "CH": "Changeup",
    "FS": "Splitter",
    "KN": "Knuckleball",
}

# Older feeds used FA/FT for the same pitches FF/SI mean now.
_TYPE_ALIAS = {"FA": "FF", "FT": "SI"}


@dataclass(frozen=True)
class _Bars:
    """One pitch qualifies by clearing any set bar. Unset bars do not apply."""

    velo: float | None = None
    ivb_hi: float | None = None
    ivb_lo: float | None = None
    arm: float | None = None
    glove: float | None = None


# Bars are "this would stop a scroll", not "this is above average".
# A 97 mph four-seamer, an 88 mph changeup, a sweeper with 15 inches of
# sweep. Tuned against the 2026-09-25 Skubal start: his 98 mph heater and
# his 89 mph changeup both clear, a middle-of-the-zone 94 mph fastball
# does not.
BARS: dict[str, _Bars] = {
    "FF": _Bars(velo=97.0, ivb_hi=18.0, arm=12.0),
    "SI": _Bars(velo=96.5, arm=16.0),
    "FC": _Bars(velo=93.0, glove=6.0),
    "SL": _Bars(velo=88.0, ivb_lo=0.0, glove=10.0),
    "ST": _Bars(glove=15.0, ivb_lo=3.0),
    "SV": _Bars(glove=15.0, ivb_lo=3.0),
    "CU": _Bars(velo=83.0, ivb_lo=-10.0, glove=12.0),
    "KC": _Bars(velo=83.0, ivb_lo=-10.0, glove=12.0),
    "CH": _Bars(velo=88.0, ivb_lo=5.0, arm=14.0),
    "FS": _Bars(velo=88.0, ivb_lo=4.0, arm=12.0),
}


@dataclass(frozen=True)
class Pitcher:
    name: str
    pitcher_id: int
    pitches: int


@dataclass(frozen=True)
class Pitch:
    pitcher_id: int
    pitcher_name: str
    throws: str
    pitch_type: str
    pitch_name: str
    velo: float
    spin: float | None
    ivb: float
    arm_side: float
    call: str
    play_id: str
    game_pk: int
    game_date: str

    @property
    def notable(self) -> bool:
        return bool(notable_reasons(self))

    @property
    def score(self) -> float:
        return score_pitch(self)


def arm_side_inches(break_horizontal: float, throws: str) -> float:
    """Inches of arm-side break. Positive runs toward the pitcher's arm.

    Stats API ``breakHorizontal`` matches Statcast ``-pfx_x * 12`` (positive
    is the catcher's left). Checked pitch-for-pitch against Savant's
    ``api_break_x_arm`` on the 2026-09-25 Skubal (L) and Betts (R) games:
    arm side is ``+breakHorizontal`` for a righty and ``-breakHorizontal``
    for a lefty, with a mean absolute error of 0.02 inches on both.
    """
    if str(throws).upper().startswith("L"):
        return -break_horizontal
    return break_horizontal


def _canonical_type(pitch_type: str) -> str:
    code = (pitch_type or "").upper()
    return _TYPE_ALIAS.get(code, code)


def notable_reasons(pitch: Pitch) -> list[str]:
    """Which bars this pitch clears. Empty means it is not worth posting."""
    bars = BARS.get(_canonical_type(pitch.pitch_type))
    if bars is None:
        return []
    reasons: list[str] = []
    if bars.velo is not None and pitch.velo >= bars.velo:
        reasons.append("velo")
    if bars.ivb_hi is not None and pitch.ivb >= bars.ivb_hi:
        reasons.append("carry")
    if bars.ivb_lo is not None and pitch.ivb <= bars.ivb_lo:
        reasons.append("drop")
    if bars.arm is not None and pitch.arm_side >= bars.arm:
        reasons.append("run")
    if bars.glove is not None and -pitch.arm_side >= bars.glove:
        reasons.append("sweep")
    return reasons


def _whiff(call: str) -> bool:
    text = call.lower()
    return "swinging strike" in text or text.strip() == "foul tip"


def score_pitch(pitch: Pitch) -> float:
    """Higher is nastier. A pitch that clears no bar scores 0.

    The result is a tiebreak with teeth: a swing-and-miss outranks a
    slightly harder pitch that was taken for a ball, and a homer is a
    penalty. The video is of one pitch, so the result is part of the clip.
    """
    bars = BARS.get(_canonical_type(pitch.pitch_type))
    reasons = notable_reasons(pitch)
    if bars is None or not reasons:
        return 0.0
    score = 0.0
    if "velo" in reasons and bars.velo is not None:
        score += 10.0 + (pitch.velo - bars.velo)
    if "carry" in reasons and bars.ivb_hi is not None:
        score += 8.0 + (pitch.ivb - bars.ivb_hi)
    if "drop" in reasons and bars.ivb_lo is not None:
        score += 8.0 + (bars.ivb_lo - pitch.ivb)
    if "run" in reasons and bars.arm is not None:
        score += 8.0 + (pitch.arm_side - bars.arm) * 0.4
    if "sweep" in reasons and bars.glove is not None:
        score += 8.0 + ((-pitch.arm_side) - bars.glove) * 0.4
    call = pitch.call.lower()
    if _whiff(call):
        score += 6.0
    elif "called strike" in call:
        score += 2.0
    elif call.startswith("foul"):
        score += 1.0
    elif "in play, out" in call:
        score += 1.0
    elif "in play, run" in call:
        score -= 3.0
    elif call.startswith("ball") or "hit by pitch" in call:
        score -= 1.0
    return score


def _round_mph(velo: float) -> int:
    """Half-up. Python's round() is bankers' rounding, and 90.5 mph should
    read as 91 in the headline, not 90."""
    return int(velo + 0.5)


def format_caption(pitch: Pitch) -> str:
    """Two-line caption: the punch line, then velocity/spin and the break.

    ``Griffin Jax, Nasty 90mph Changeup. 👌`` is the shape. The second line
    is the pitch's own velocity, spin, induced vertical break, and horizontal
    break, signed to the pitcher's arm.
    """
    code = _canonical_type(pitch.pitch_type)
    pitch_name = PITCH_SHORT.get(pitch.pitch_type.upper(), "") or PITCH_SHORT.get(code, pitch.pitch_name or "Pitch")
    headline_velo = _round_mph(pitch.velo)
    spin = ""
    if pitch.spin and pitch.spin > 0:
        spin = f" · {int(pitch.spin + 0.5):,} rpm"
    if pitch.arm_side >= 0.5:
        horizontal = f'{pitch.arm_side:.1f}" arm-side'
    elif pitch.arm_side <= -0.5:
        horizontal = f'{-pitch.arm_side:.1f}" glove-side'
    else:
        horizontal = '0.0" HB'
    return (
        f"{pitch.pitcher_name}, Nasty {headline_velo}mph {pitch_name}. \U0001F44C\n"
        f"\n"
        f"{pitch.velo:.1f} mph{spin}\n"
        f'{pitch.ivb:.1f}" IVB · {horizontal}'
    )


def candidate_season(today: date) -> int:
    """First guess at which season to draw from. March 20 is a few days
    before a normal opening day; a year that has not actually started is
    corrected later, when its pitcher board comes back empty."""
    if today.month < 3 or (today.month == 3 and today.day < 20):
        return today.year - 1
    return today.year


def choose_floor(pitch_counts: list[int]) -> int | None:
    """Pitch minimum that still leaves a real pool.

    250 is the same floor the pitching summary uses, and a finished season
    clears it easily. The first weeks of a season do not: drop the floor
    rather than posting nothing until May. None means the board is too thin
    to use at all (opening week, or a year that has not started).
    """
    for floor, need in ((250, 40), (80, 40), (40, 15)):
        if sum(count >= floor for count in pitch_counts) >= need:
            return floor
    return None


def apply_floor(pitchers: list[Pitcher]) -> list[Pitcher]:
    floor = choose_floor([p.pitches for p in pitchers])
    if floor is None:
        return []
    return [p for p in pitchers if p.pitches >= floor]


def choose_pool_source(
    board: list[Pitcher] | None,
    recent_games_exist: bool,
    previous_board: list[Pitcher] | None,
) -> str:
    """Where today's pitcher comes from.

    ``season``     this year's board is big enough
    ``recent``     the year has started but the board has not filled in;
                   take arms from games in the last 10 days
    ``previous``   this year has no games yet (or the board is empty and
                   nothing has been played); use the completed season
    ``unavailable`` the board could not be fetched, or neither year has arms
    """
    if board is None:
        return "unavailable"
    if apply_floor(board):
        return "season"
    if recent_games_exist:
        return "recent"
    if previous_board and apply_floor(previous_board):
        return "previous"
    return "unavailable"


def is_player_name(tag: str) -> bool:
    """True for ``Tarik Skubal``, false for a slug, a date, or a pitch code."""
    if not tag or tag[0].isdigit() or any(ch in tag for ch in "_/\\"):
        return False
    parts = tag.split()
    return len(parts) >= 2 and all(part[:1].isalpha() for part in parts)


def order_candidates(
    pitchers: list[Pitcher],
    own: set[str],
    recent: set[str],
    last_name: str | None,
    rng: random.Random,
    override: str = "",
    same_day: set[str] | None = None,
) -> list[Pitcher]:
    """Random order, skipping arms this post has already used.

    ``own`` is everyone this generator has featured. ``recent`` is every
    player name in the last few days of posts, so the clip does not repeat
    the morning card. When ``own`` covers the whole pool the post has lapped
    the league; start over, still skipping whoever went out last.
    ``same_day`` is everyone who already has a clip on today's Eastern Time
    date. They stay skipped even after the pool wraps, so the 1 PM clip and
    the 8 PM clip are never the same arm. ``override`` is the workflow's
    ``player`` input and ignores the name filters. It does not make a
    posted pitch legal again; that check is on the pitch id.
    """
    blocked_today = same_day or set()
    if override.strip():
        wanted = override.strip().lower()
        return [p for p in pitchers if p.name.lower() == wanted]
    fresh = [
        p for p in pitchers
        if p.name not in own and p.name not in recent and p.name not in blocked_today
    ]
    if not fresh:
        fresh = [p for p in pitchers if p.name not in own and p.name not in blocked_today]
    if not fresh:
        fresh = [
            p for p in pitchers
            if p.name != last_name and p.name not in blocked_today
        ]
    if not fresh:
        fresh = [p for p in pitchers if p.name not in blocked_today]
    out = list(fresh)
    rng.shuffle(out)
    return out


def prefer_recent(
    games: list[tuple[str, int]], today: date, in_season: bool
) -> list[tuple[str, int]]:
    """During the season, this pitcher's games from the last three weeks.

    An offseason date keeps the whole log: there are no recent games, and a
    September pitch is the right thing to post in December. A pitcher who
    has not thrown in three weeks (injured, or out of the postseason) falls
    back to his full log so the post still has somewhere to look.
    """
    if not in_season:
        return list(games)
    cutoff = (today - timedelta(days=21)).isoformat()
    recent = [game for game in games if game[0] >= cutoff]
    return recent or list(games)


def games_to_sample(
    games: list[tuple[str, int]],
    today: date,
    in_season: bool,
    rng: random.Random,
    limit: int = MAX_GAMES,
) -> list[tuple[str, int]]:
    seen: set[int] = set()
    uniq: list[tuple[str, int]] = []
    for game_date, game_pk in prefer_recent(games, today, in_season):
        if game_pk in seen:
            continue
        seen.add(game_pk)
        uniq.append((game_date, game_pk))
    rng.shuffle(uniq)
    return uniq[:limit]


def pitches_in_game(
    pbp: dict, pitcher: Pitcher, game_pk: int, game_date: str
) -> list[Pitch]:
    """Every tracked pitch this pitcher threw in one play-by-play."""
    out: list[Pitch] = []
    for play in pbp.get("allPlays") or []:
        matchup = play.get("matchup") or {}
        who = matchup.get("pitcher") or {}
        try:
            if int(who.get("id") or 0) != pitcher.pitcher_id:
                continue
        except (TypeError, ValueError):
            continue
        throws = ((matchup.get("pitchHand") or {}).get("code") or "R")
        for event in play.get("playEvents") or []:
            pitch = _pitch_from_event(event, pitcher, throws, game_pk, game_date)
            if pitch is not None:
                out.append(pitch)
    return out


def _pitch_from_event(
    event: dict, pitcher: Pitcher, throws: str, game_pk: int, game_date: str
) -> Pitch | None:
    if not event.get("isPitch"):
        return None
    play_id = event.get("playId")
    if not play_id:
        return None
    pitch_data = event.get("pitchData") or {}
    breaks = pitch_data.get("breaks") or {}
    velo = pitch_data.get("startSpeed")
    ivb = breaks.get("breakVerticalInduced")
    horizontal = breaks.get("breakHorizontal")
    if velo is None or ivb is None or horizontal is None:
        return None
    try:
        velo_f = float(velo)
        ivb_f = float(ivb)
        horizontal_f = float(horizontal)
    except (TypeError, ValueError):
        return None
    if not 60.0 <= velo_f <= 110.0:
        return None
    details = event.get("details") or {}
    raw_type = ((details.get("type") or {}).get("code") or "").upper()
    pitch_type = _canonical_type(raw_type)
    if pitch_type not in BARS:
        return None
    spin = breaks.get("spinRate")
    try:
        spin_f = float(spin) if spin is not None else None
    except (TypeError, ValueError):
        spin_f = None
    call = ((details.get("call") or {}).get("description") or "")
    return Pitch(
        pitcher_id=pitcher.pitcher_id,
        pitcher_name=pitcher.name,
        throws=throws,
        pitch_type=pitch_type,
        pitch_name=PITCH_SHORT.get(raw_type, PITCH_SHORT.get(pitch_type, pitch_type)),
        velo=velo_f,
        spin=spin_f,
        ivb=ivb_f,
        arm_side=arm_side_inches(horizontal_f, throws),
        call=call,
        play_id=str(play_id),
        game_pk=game_pk,
        game_date=game_date,
    )


def count_pitchers(pbp: dict) -> dict[int, tuple[str, int]]:
    """pitcher id -> (name, tracked-pitch count) for one game."""
    totals: dict[int, tuple[str, int]] = {}
    for play in pbp.get("allPlays") or []:
        who = (play.get("matchup") or {}).get("pitcher") or {}
        try:
            pid = int(who.get("id") or 0)
        except (TypeError, ValueError):
            continue
        if not pid:
            continue
        name = who.get("fullName") or totals.get(pid, ("", 0))[0]
        n = totals.get(pid, (name, 0))[1]
        for event in play.get("playEvents") or []:
            if event.get("isPitch") and (event.get("pitchData") or {}).get("startSpeed"):
                n += 1
        totals[pid] = (name, n)
    return totals


def _get(url: str, params: dict | None = None, timeout: int = 30) -> requests.Response | None:
    for attempt in range(3):
        try:
            resp = requests.get(url, params=params, timeout=timeout, headers=_HEADERS)
            resp.raise_for_status()
            return resp
        except Exception as exc:  # noqa: BLE001 — one bad response should retry, not kill the day
            log.warning("GET %s failed (attempt %d): %s", url, attempt + 1, exc)
            time.sleep(1.5 * (attempt + 1))
    return None


def _flip_name(raw: str) -> str:
    text = str(raw).strip()
    if "," not in text:
        return text
    last, first = [part.strip() for part in text.split(",", 1)]
    return f"{first} {last}".strip()


def fetch_board(season: int) -> list[Pitcher] | None:
    """Qualified-ish pitcher list for one season. None means the request failed."""
    resp = _get(
        _BOARD_URL,
        params={
            "year": season,
            "type": "pitcher",
            "filter": "",
            "min": 50,
            "selections": "pitch_count,pitch_hand,p_game",
            "chart": "false",
            "x": "p_game",
            "y": "p_game",
            "r": "no",
            "chartType": "beeswarm",
            "csv": "true",
        },
        timeout=60,
    )
    if resp is None:
        return None
    try:
        frame = pd.read_csv(io.StringIO(resp.text))
    except Exception:
        log.warning("Savant pitcher board for %s was not a CSV", season, exc_info=True)
        return None
    if frame.empty or "player_id" not in frame.columns:
        log.info("Savant pitcher board for %s is empty", season)
        return []
    name_col = "last_name, first_name"
    out: list[Pitcher] = []
    seen: set[int] = set()
    for _, row in frame.iterrows():
        name = _flip_name(row.get(name_col, ""))
        pid = pd.to_numeric(row.get("player_id"), errors="coerce")
        pitches = pd.to_numeric(row.get("pitch_count"), errors="coerce")
        if not name or pd.isna(pid) or pd.isna(pitches):
            continue
        pitcher_id = int(pid)
        if pitcher_id in seen:
            continue
        seen.add(pitcher_id)
        out.append(Pitcher(name, pitcher_id, int(pitches)))
    log.info("Savant pitcher board %s: %d pitchers", season, len(out))
    return out


def _final_games(start: date, end: date) -> list[tuple[str, int]]:
    if end < start:
        return []
    resp = _get(
        f"{MLB_API_BASE}/schedule",
        params={
            "sportId": 1,
            "startDate": start.isoformat(),
            "endDate": end.isoformat(),
            "gameTypes": "R,F,D,L,W",
        },
        timeout=40,
    )
    if resp is None:
        return []
    data = resp.json()
    games: list[tuple[str, int]] = []
    for day in data.get("dates") or []:
        for game in day.get("games") or []:
            state = ((game.get("status") or {}).get("detailedState") or "")
            if "Final" not in state:
                continue
            game_pk = game.get("gamePk")
            official = game.get("officialDate") or day.get("date")
            if game_pk and official:
                games.append((str(official), int(game_pk)))
    return games


def fetch_game_log(pitcher_id: int, season: int) -> list[tuple[str, int]] | None:
    """(date, gamePk) for the regular season and the postseason. None on failure."""
    resp = _get(
        f"{MLB_API_BASE}/people/{pitcher_id}/stats",
        params={
            "stats": "gameLog",
            "group": "pitching",
            "season": season,
            "gameType": "R,F,D,L,W",
        },
        timeout=30,
    )
    if resp is None:
        return None
    stats = (resp.json().get("stats") or [])
    if not stats:
        return []
    games: list[tuple[str, int]] = []
    for split in stats[0].get("splits") or []:
        game = split.get("game") or {}
        game_pk = game.get("gamePk")
        day = split.get("date")
        if game_pk and day:
            games.append((str(day), int(game_pk)))
    return games


def fetch_pbp(game_pk: int) -> dict | None:
    resp = _get(f"{MLB_API_BASE}/game/{game_pk}/playByPlay", timeout=40)
    if resp is None:
        return None
    try:
        return resp.json()
    except Exception:
        log.warning("Play-by-play for %s was not JSON", game_pk, exc_info=True)
        return None


def pitchers_from_games(games: list[tuple[str, int]], rng: random.Random) -> list[Pitcher]:
    """Arms who threw at least 15 tracked pitches in a sample of recent games.

    Used only while a new season's Savant board is still too thin to be a
    pool. Fifteen pitches drops the position player who came in for the
    eighth, without waiting for anyone to face 50 batters.
    """
    ordered = list(games)
    rng.shuffle(ordered)
    totals: dict[int, tuple[str, int]] = {}
    for _game_date, game_pk in ordered[:8]:
        pbp = fetch_pbp(game_pk)
        if not pbp:
            continue
        for pid, (name, count) in count_pitchers(pbp).items():
            prev_name, prev_count = totals.get(pid, (name, 0))
            totals[pid] = (name or prev_name, prev_count + count)
        qualified = sum(1 for _name, count in totals.values() if count >= 15)
        if qualified >= 20:
            break
    return [
        Pitcher(name, pid, count)
        for pid, (name, count) in totals.items()
        if name and count >= 15
    ]


def _dry_run() -> bool:
    return os.environ.get("TJSTATS_DRY_RUN") == "1"


def et_today(now: datetime | None = None) -> str:
    """Eastern Time calendar day, as ``YYYY-MM-DD``."""
    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(_ET).date().isoformat()


def et_day(iso_timestamp: str) -> str | None:
    """Eastern Time date for a history timestamp. Naive timestamps are UTC."""
    if not iso_timestamp:
        return None
    try:
        parsed = datetime.fromisoformat(iso_timestamp)
    except ValueError:
        return iso_timestamp[:10]
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(_ET).date().isoformat()


def posted_pitch_identities(posts: list[dict]) -> set[str]:
    """Play ids, and ``game_pk:play_id`` when a row has both.

    A reservation with no tweet id counts. The evening run has to see the
    afternoon pitch before that pitch has a tweet id, and a concurrent run
    has to see a claim that has not been pushed yet.
    """
    found: set[str] = set()
    for entry in posts:
        if entry.get("generator") != "pitch_clip":
            continue
        tags = entry.get("tags") or []
        play_id = str(tags[3]) if len(tags) > 3 and tags[3] else ""
        game_pk = str(tags[4]) if len(tags) > 4 and tags[4] else ""
        if play_id:
            found.add(play_id)
        if play_id and game_pk:
            found.add(f"{game_pk}:{play_id}")
    return found


def is_repeat_pitch(pitch: Pitch, used: set[str]) -> bool:
    """True when this pitch's play id or ``game_pk:play_id`` was already used."""
    if not pitch.play_id or pitch.play_id in used:
        return True
    return f"{pitch.game_pk}:{pitch.play_id}" in used


def rank_unposted(pitches: list[Pitch], used: set[str]) -> list[Pitch]:
    """Notable pitches that have not been posted, nastiest first."""
    fresh = [pitch for pitch in pitches if pitch.notable and not is_repeat_pitch(pitch, used)]
    fresh.sort(key=lambda pitch: pitch.score, reverse=True)
    return fresh


def pitchers_posted_on_et_day(posts: list[dict], day: str) -> set[str]:
    """Pitcher names with a pitch_clip row whose timestamp falls on ``day`` in ET."""
    names: set[str] = set()
    for entry in posts:
        if entry.get("generator") != "pitch_clip":
            continue
        if et_day(str(entry.get("date") or "")) != day:
            continue
        tags = entry.get("tags") or []
        if len(tags) > 1 and tags[1]:
            names.add(str(tags[1]))
    return names


def exclusions_from_posts(
    posts: list[dict], today_et: str
) -> tuple[set[str], set[str], str | None, set[str]]:
    """``own`` names, recent names, last clip name, and today's clip names."""
    own: set[str] = set()
    for entry in posts:
        if entry.get("generator") != "pitch_clip":
            continue
        tags = entry.get("tags") or []
        if len(tags) > 1 and tags[1]:
            own.add(str(tags[1]))
    recent: set[str] = set()
    for entry in posts[-RECENT_POSTS:]:
        tags = entry.get("tags") or []
        if len(tags) > 1 and is_player_name(str(tags[1])):
            recent.add(str(tags[1]))
    last: str | None = None
    for entry in reversed(posts):
        if entry.get("generator") != "pitch_clip":
            continue
        tags = entry.get("tags") or []
        if len(tags) > 1 and tags[1]:
            last = str(tags[1])
        break
    same_day = pitchers_posted_on_et_day(posts, today_et)
    return own, recent, last, same_day


def _posted_snapshot() -> list[dict]:
    from ..post_history import history_lock, load_history

    with history_lock():
        return list(load_history().get("posts", []))


def _refresh_posted_clips() -> None:
    """On Actions, fold in a clip that was pushed after this job checked out."""
    if os.environ.get("GITHUB_ACTIONS") != "true" or _dry_run():
        return
    from ..post_history import refresh_from_origin

    try:
        refresh_from_origin()
    except Exception:
        log.warning("Pitch clip: could not refresh post history", exc_info=True)


def claim_pitch_clip(tags: list[str]) -> str:
    """Claim ``tags`` in post history before the tweet is sent.

    Returns ``ok`` when this process now owns the pitch, ``pitch`` when that
    play id is already claimed or posted, and ``pitcher`` when the arm
    already has a clip today (Eastern Time). The write is locked, so two
    local runs cannot both walk away with the same pitch.
    """
    from ..post_history import history_lock, load_history, save_history, trim_posts

    play_id = str(tags[3]) if len(tags) > 3 and tags[3] else ""
    name = str(tags[1]) if len(tags) > 1 and tags[1] else ""
    game_pk = str(tags[4]) if len(tags) > 4 and tags[4] else ""
    if not play_id:
        return "pitch"
    override = os.environ.get("PITCHER_OVERRIDE", "").strip()
    with history_lock():
        history = load_history()
        posts = history.setdefault("posts", [])
        used = posted_pitch_identities(posts)
        if play_id in used or (game_pk and f"{game_pk}:{play_id}" in used):
            return "pitch"
        if name and name in pitchers_posted_on_et_day(posts, et_today()) and not override:
            return "pitcher"
        posts.append({
            "date": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "generator": "pitch_clip",
            "tweet_id": "",
            "tags": list(tags),
        })
        history["posts"] = trim_posts(posts)
        save_history(history)
        return "ok"


def release_pitch_clip(tags: list[str]) -> None:
    """Drop an unposted claim. A row that already has a tweet id stays."""
    from ..post_history import history_lock, load_history, save_history

    play_id = str(tags[3]) if len(tags) > 3 and tags[3] else ""
    if not play_id:
        return
    with history_lock():
        history = load_history()
        posts = history.get("posts", [])
        kept = []
        removed = False
        for entry in posts:
            etags = entry.get("tags") or []
            if (
                not removed
                and entry.get("generator") == "pitch_clip"
                and not entry.get("tweet_id")
                and len(etags) > 3
                and str(etags[3]) == play_id
            ):
                removed = True
                continue
            kept.append(entry)
        if removed:
            history["posts"] = kept
            save_history(history)


def _clip_for_pitcher(
    pitcher: Pitcher,
    season: int,
    today: date,
    in_season_now: bool,
    rng: random.Random,
) -> PostContent | None:
    override = os.environ.get("PITCHER_OVERRIDE", "").strip()
    if not override and pitcher.name in pitchers_posted_on_et_day(_posted_snapshot(), et_today()):
        log.info("%s already has a pitch clip today", pitcher.name)
        return None
    games = fetch_game_log(pitcher.pitcher_id, season)
    if games is None:
        log.info("Game log failed for %s", pitcher.name)
        return None
    if not games:
        log.info("No %s game log for %s", season, pitcher.name)
        return None
    sample = games_to_sample(games, today, in_season_now, rng)
    for game_date, game_pk in sample:
        pbp = fetch_pbp(game_pk)
        if not pbp:
            continue
        pitches = pitches_in_game(pbp, pitcher, game_pk, game_date)
        used = posted_pitch_identities(_posted_snapshot())
        notable = [pitch for pitch in pitches if pitch.notable]
        ranked = rank_unposted(pitches, used)
        if not notable:
            log.info(
                "%s on %s: %d tracked pitches, none notable",
                pitcher.name, game_date, len(pitches),
            )
            continue
        if not ranked:
            log.info(
                "%s on %s: %d notable pitches, all already posted",
                pitcher.name, game_date, len(notable),
            )
            continue
        for pitch in ranked[:MAX_VIDEOS_PER_GAME]:
            filename = f"pitchclip_{pitcher.pitcher_id}_{pitch.play_id[:8]}.mp4"
            path = download_play_clip(pitch.play_id, filename)
            if path is None:
                continue
            text = format_caption(pitch)
            reasons = ",".join(notable_reasons(pitch)) or "none"
            log.info(
                "Selected %s %s %.1f mph on %s (game %s), %s, call %s, "
                "IVB %.1f, arm-side %.1f, spin %s, score %.1f [%s], play %s",
                pitcher.name,
                pitch.pitch_type,
                pitch.velo,
                game_date,
                game_pk,
                pitch.pitch_name,
                pitch.call or "unknown",
                pitch.ivb,
                pitch.arm_side,
                f"{pitch.spin:.0f}" if pitch.spin else "n/a",
                pitch.score,
                reasons,
                pitch.play_id,
            )
            tags = [
                "pitch_clip", pitcher.name, pitch.pitch_type, pitch.play_id, str(game_pk),
            ]
            content = PostContent(
                text=text,
                video_path=path,
                alt_text=(
                    f"{pitcher.name} throws a {pitch.velo:.1f} mph {pitch.pitch_name}"
                ),
                tags=tags,
            )
            if _dry_run():
                return content
            claimed = claim_pitch_clip(tags)
            if claimed == "ok":
                return content
            if claimed == "pitcher":
                log.info("%s already has a pitch clip today", pitcher.name)
                return None
            log.info("Pitch %s was claimed by another run", pitch.play_id)
        log.info("%s on %s: notable pitches had no video", pitcher.name, game_date)
    return None


class PitchClipGenerator(ContentGenerator):
    """One standout pitch, the clip, and the pitch's velocity and movement."""

    name = "pitch_clip"

    async def generate(self) -> PostContent:
        _refresh_posted_clips()
        today = date.today()
        season = candidate_season(today)
        board = fetch_board(season)
        if board is None:
            log.warning("Pitch clip: Savant board for %s could not be fetched", season)
            return PostContent(text="")

        recent_games = _final_games(today - timedelta(days=10), today)
        previous: list[Pitcher] | None = None
        source = choose_pool_source(board, bool(recent_games), None)
        if source == "previous" or (source == "unavailable" and not recent_games):
            # ``unavailable`` with no recent games still might be an empty
            # new-year board. Try the completed season before giving up.
            # A failed (None) board already returned above.
            previous = fetch_board(season - 1)
            source = choose_pool_source(board, bool(recent_games), previous)

        if source == "season":
            pool = apply_floor(board)
        elif source == "recent":
            log.info(
                "Pitch clip: %s board is too thin; sampling pitchers from %d recent games",
                season, len(recent_games),
            )
            pool = pitchers_from_games(recent_games, random.Random())
        elif source == "previous" and previous is not None:
            log.info("Pitch clip: %s has no usable pool; using %s", season, season - 1)
            season -= 1
            pool = apply_floor(previous)
        else:
            log.warning("Pitch clip: no pitcher pool for %s", today)
            return PostContent(text="")

        if not pool:
            log.warning("Pitch clip: pitcher pool came back empty (%s)", source)
            return PostContent(text="")

        in_season_now = bool(recent_games)
        own, recent_names, last, same_day = exclusions_from_posts(
            _posted_snapshot(), et_today()
        )
        override = os.environ.get("PITCHER_OVERRIDE", "")
        ordered = order_candidates(
            pool, own, recent_names, last, random.Random(), override, same_day
        )
        if override.strip() and not ordered:
            log.warning("PITCHER_OVERRIDE %r is not in the %s pool", override, season)
            return PostContent(text="")
        if not ordered:
            log.warning("Pitch clip: every candidate was filtered out")
            return PostContent(text="")

        limit = 1 if override.strip() else MAX_PITCHERS
        log.info(
            "Pitch clip pool: season %s, %d pitchers via %s, trying %d",
            season, len(ordered), source, min(limit, len(ordered)),
        )
        for pitcher in ordered[:limit]:
            log.info("Trying %s (%s pitches, id %s)", pitcher.name, pitcher.pitches, pitcher.pitcher_id)
            try:
                content = _clip_for_pitcher(
                    pitcher, season, today, in_season_now, random.Random()
                )
            except Exception:
                log.warning("Pitch clip failed for %s", pitcher.name, exc_info=True)
                continue
            if content is not None and content.text:
                return content
        log.warning("Pitch clip: no notable pitch with a video in the arms that were tried")
        return PostContent(text="")
