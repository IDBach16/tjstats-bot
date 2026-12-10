"""Pitch-clip selection, caption, season, and schedule wiring.

The network path (Savant board, play-by-play, the clip itself) is what
``python -m src.main --dry-run --generator pitch_clip`` exercises. These
tests cover the decisions that path is built on, without posting and
without fetching.
"""

import json
import os
import random
import tempfile
import threading
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

# config.py reads the X keys at import. The tests never post.
os.environ.setdefault("X_API_KEY", "dry-run")
os.environ.setdefault("X_API_SECRET", "dry-run")
os.environ.setdefault("X_ACCESS_TOKEN", "dry-run")
os.environ.setdefault("X_ACCESS_TOKEN_SECRET", "dry-run")
os.environ.setdefault("X_BEARER_TOKEN", "dry-run")
os.environ.setdefault("PITCH_PROFILER_API_KEY", "dry-run")

from src.content.base import PostContent  # noqa: E402
from src.content.pitch_clip import (  # noqa: E402
    Pitch,
    Pitcher,
    _clip_for_pitcher,
    apply_floor,
    arm_side_inches,
    candidate_season,
    choose_floor,
    choose_pool_source,
    claim_pitch_clip,
    et_day,
    exclusions_from_posts,
    format_caption,
    games_to_sample,
    is_player_name,
    is_repeat_pitch,
    notable_reasons,
    order_candidates,
    pitchers_posted_on_et_day,
    pitches_in_game,
    posted_pitch_identities,
    rank_unposted,
    release_pitch_clip,
    score_pitch,
)
from src.main import _by_name, _generate_and_post  # noqa: E402
from src import main as main_mod  # noqa: E402
from src import post_history  # noqa: E402
from src.post_history import merge_posts, merged_history_is_safe, trim_posts  # noqa: E402
from src.scheduler import GENERATORS, SCHEDULE, record_post  # noqa: E402

ROOT = Path(__file__).resolve().parent


def _pitch(**overrides) -> Pitch:
    base = dict(
        pitcher_id=643377,
        pitcher_name="Griffin Jax",
        throws="R",
        pitch_type="CH",
        pitch_name="Changeup",
        velo=90.2,
        spin=1842,
        ivb=2.1,
        arm_side=15.4,
        call="Swinging Strike",
        play_id="abc",
        game_pk=1,
        game_date="2026-08-12",
    )
    base.update(overrides)
    return Pitch(**base)


def _arms(*pairs: tuple[str, int]) -> list[Pitcher]:
    return [Pitcher(name, i + 1, pitches) for i, (name, pitches) in enumerate(pairs)]


class ArmSideTests(unittest.TestCase):
    def test_righty_positive_break_is_arm_side(self):
        # 2026-09-25 Betts splitter: breakHorizontal matched +api_break_x_arm.
        self.assertAlmostEqual(arm_side_inches(8.6, "R"), 8.6)

    def test_lefty_negative_break_is_arm_side(self):
        # 2026-09-25 Skubal changeup: breakHorizontal -12.1, arm side +12.1.
        self.assertAlmostEqual(arm_side_inches(-12.1, "L"), 12.1)

    def test_lefty_positive_break_is_glove_side(self):
        self.assertAlmostEqual(arm_side_inches(3.1, "L"), -3.1)


class CaptionTests(unittest.TestCase):
    def test_changeup_matches_the_punchy_shape(self):
        text = format_caption(_pitch())
        self.assertEqual(
            text,
            "Griffin Jax, Nasty 90mph Changeup. \U0001F44C\n"
            "\n"
            "90.2 mph · 1,842 rpm\n"
            '2.1" IVB · 15.4" arm-side',
        )
        self.assertLess(len(text), 280)

    def test_half_mph_rounds_half_up(self):
        text = format_caption(_pitch(velo=90.5, pitch_type="FF", pitch_name="4-Seam"))
        self.assertIn("Nasty 91mph 4-Seam", text)

    def test_glove_side_and_negative_ivb(self):
        text = format_caption(_pitch(
            pitcher_name="Tarik Skubal",
            pitch_type="ST",
            pitch_name="Sweeper",
            velo=84.4,
            spin=2680,
            ivb=-2.4,
            arm_side=-16.8,
            call="Swinging Strike",
        ))
        self.assertIn("Nasty 84mph Sweeper", text)
        self.assertIn('16.8" glove-side', text)
        self.assertIn('-2.4" IVB', text)
        self.assertIn("2,680 rpm", text)

    def test_missing_spin_drops_the_rpm_clause(self):
        text = format_caption(_pitch(spin=None))
        self.assertNotIn("rpm", text)
        self.assertIn("90.2 mph\n", text)


class NotablePitchTests(unittest.TestCase):
    def test_hard_changeup_with_fade_is_notable(self):
        pitch = _pitch()
        reasons = notable_reasons(pitch)
        self.assertIn("velo", reasons)
        self.assertIn("run", reasons)
        self.assertGreater(score_pitch(pitch), 0)

    def test_ordinary_fastball_is_not_notable(self):
        pitch = _pitch(
            pitch_type="FF", pitch_name="4-Seam", velo=93.4, ivb=15.0, arm_side=6.0,
            call="Ball",
        )
        self.assertEqual(notable_reasons(pitch), [])
        self.assertEqual(score_pitch(pitch), 0)

    def test_whiff_outranks_a_harder_ball(self):
        harder_ball = _pitch(
            pitch_type="FF", pitch_name="4-Seam", velo=99.0, ivb=16.0, arm_side=2.0,
            call="Ball",
        )
        miss = _pitch(
            pitch_type="FF", pitch_name="4-Seam", velo=97.5, ivb=16.0, arm_side=2.0,
            call="Swinging Strike",
        )
        self.assertGreater(score_pitch(miss), score_pitch(harder_ball))

    def test_riding_fastball_clears_on_carry(self):
        pitch = _pitch(
            pitch_type="FF", pitch_name="4-Seam", velo=94.0, ivb=19.2, arm_side=4.0,
            call="Called Strike",
        )
        self.assertIn("carry", notable_reasons(pitch))


class SeasonAndPoolTests(unittest.TestCase):
    def test_offseason_and_next_opening_day(self):
        self.assertEqual(candidate_season(date(2026, 12, 1)), 2026)
        self.assertEqual(candidate_season(date(2027, 1, 15)), 2026)
        self.assertEqual(candidate_season(date(2027, 3, 19)), 2026)
        self.assertEqual(candidate_season(date(2027, 3, 25)), 2027)
        self.assertEqual(candidate_season(date(2027, 6, 1)), 2027)

    def test_floor_drops_early_in_a_season_and_refuses_a_handful(self):
        self.assertEqual(choose_floor([300] * 50), 250)
        self.assertEqual(choose_floor([100] * 45), 80)
        self.assertEqual(choose_floor([50] * 20), 40)
        self.assertIsNone(choose_floor([30] * 10))
        self.assertEqual(apply_floor(_arms(("A B", 100), ("C D", 40))), [])

    def test_pool_source(self):
        fat = _arms(*((f"Arm {i}", 1000) for i in range(50)))
        thin = _arms(("Only Arm", 12))
        self.assertEqual(choose_pool_source(fat, False, None), "season")
        self.assertEqual(choose_pool_source(thin, True, fat), "recent")
        self.assertEqual(choose_pool_source(thin, False, fat), "previous")
        self.assertEqual(choose_pool_source(None, True, fat), "unavailable")
        self.assertEqual(choose_pool_source(thin, False, thin), "unavailable")

    def test_order_skips_featured_arms_then_wraps(self):
        arms = _arms(("A B", 1000), ("C D", 1000), ("E F", 1000), ("G H", 1000))
        rng = random.Random(1)
        picked = order_candidates(arms, own={"A B"}, recent={"C D"}, last_name=None, rng=rng)
        self.assertEqual({p.name for p in picked}, {"E F", "G H"})

        wrapped = order_candidates(
            arms, own={p.name for p in arms}, recent=set(), last_name="G H", rng=rng,
        )
        self.assertEqual({p.name for p in wrapped}, {"A B", "C D", "E F"})

    def test_override_ignores_history(self):
        arms = _arms(("A B", 1000), ("C D", 1000))
        picked = order_candidates(
            arms, own={"A B"}, recent=set(), last_name=None,
            rng=random.Random(0), override="a b",
        )
        self.assertEqual([p.name for p in picked], ["A B"])

    def test_offseason_samples_the_whole_log_in_season_prefers_recent(self):
        games = [("2026-08-01", 1), ("2026-09-15", 2), ("2026-09-18", 3), ("2026-09-15", 2)]
        offseason = games_to_sample(games, date(2026, 12, 1), False, random.Random(0), limit=10)
        self.assertEqual(sorted(offseason), [("2026-08-01", 1), ("2026-09-15", 2), ("2026-09-18", 3)])
        in_season = games_to_sample(games, date(2026, 9, 20), True, random.Random(0), limit=10)
        self.assertEqual({g[0] for g in in_season}, {"2026-09-15", "2026-09-18"})

    def test_name_tags(self):
        self.assertTrue(is_player_name("Tarik Skubal"))
        self.assertTrue(is_player_name("Jesús Luzardo"))
        self.assertFalse(is_player_name("FF"))
        self.assertFalse(is_player_name("no_game"))
        self.assertFalse(is_player_name("2026-07-22"))
        self.assertFalse(is_player_name("hitter_analysis_luke_raley"))


class PlayByPlayTests(unittest.TestCase):
    def test_parses_break_sign_and_skips_a_pitch_without_video(self):
        jax = Pitcher("Griffin Jax", 643377, 900)
        pbp = {"allPlays": [{
            "matchup": {
                "pitcher": {"id": 643377, "fullName": "Griffin Jax"},
                "pitchHand": {"code": "R"},
            },
            "playEvents": [
                {
                    "isPitch": True,
                    "playId": "has-video",
                    "pitchData": {
                        "startSpeed": 90.4,
                        "breaks": {
                            "breakVerticalInduced": 1.5,
                            # Righty arm side is +breakHorizontal (catcher's left).
                            "breakHorizontal": 16.2,
                            "spinRate": 1760,
                        },
                    },
                    "details": {
                        "type": {"code": "CH", "description": "Changeup"},
                        "call": {"description": "Swinging Strike"},
                    },
                },
                {
                    "isPitch": True,
                    "pitchData": {"startSpeed": 99.0, "breaks": {
                        "breakVerticalInduced": 18.0, "breakHorizontal": 2.0, "spinRate": 2400,
                    }},
                    "details": {"type": {"code": "FF"}, "call": {"description": "Called Strike"}},
                },
            ],
        }, {
            "matchup": {
                "pitcher": {"id": 669373, "fullName": "Tarik Skubal"},
                "pitchHand": {"code": "L"},
            },
            "playEvents": [{
                "isPitch": True,
                "playId": "lefty",
                "pitchData": {
                    "startSpeed": 89.2,
                    "breaks": {
                        "breakVerticalInduced": 8.0,
                        "breakHorizontal": -12.1,
                        "spinRate": 1871,
                    },
                },
                "details": {
                    "type": {"code": "CH", "description": "Changeup"},
                    "call": {"description": "Called Strike"},
                },
            }],
        }]}
        pitches = pitches_in_game(pbp, jax, 822000, "2026-08-01")
        self.assertEqual(len(pitches), 1)
        self.assertEqual(pitches[0].play_id, "has-video")
        self.assertAlmostEqual(pitches[0].arm_side, 16.2)
        self.assertTrue(pitches[0].notable)

        lefty = pitches_in_game(pbp, Pitcher("Tarik Skubal", 669373, 3000), 1, "2026-09-25")
        self.assertAlmostEqual(lefty[0].arm_side, 12.1)


class ScheduleWiringTests(unittest.TestCase):
    def test_every_day_has_its_own_slot_and_the_noon_rotation_is_unchanged(self):
        self.assertIn("pitch_clip", GENERATORS)
        ideas = []
        for dow, gens in SCHEDULE.items():
            self.assertEqual(gens[0].__name__, "PitchingSummaryGenerator")
            self.assertEqual(gens[1].__name__, "HitterAnalysisGenerator")
            self.assertEqual(gens[3].__name__, "PitchClipGenerator")
            ideas.append(gens[2])
        # The evening slot still cycles the same four ideas. Day 0 and day 4
        # (Monday and Friday) share one, so adding the pitch clip did not
        # shift the noon rotation.
        self.assertEqual(len({id(g) for g in ideas}), 4)
        self.assertIs(ideas[0], ideas[4])

    def test_biomechanics_slot_does_not_resolve_to_the_pitch_clip(self):
        class Gen:
            def __init__(self, name):
                self.name = name

        gens = [Gen(n) for n in (
            "pitching_summary", "hitter_analysis", "throw_it_more", "pitch_clip",
        )]
        self.assertEqual(_by_name(gens, "pitch_clip").name, "pitch_clip")
        self.assertIsNone(_by_name(gens, "biomechanics_101"))

    def test_workflow_hour_and_playwright_install(self):
        text = (ROOT / ".github" / "workflows" / "daily-post.yml").read_text()
        self.assertIn("cron: '0 18 * * *'", text)
        self.assertIn("cron: '0 1 * * *'", text)
        self.assertIn("- pitch_clip", text)
        self.assertEqual(
            [line.strip() for line in text.splitlines() if line.strip().startswith("- cron:")],
            [
                "- cron: '0 15 * * *'",
                "- cron: '0 16 * * *'",
                "- cron: '0 17 * * *'",
                "- cron: '0 18 * * *'",
                "- cron: '0 19 * * *'",
                "- cron: '0 1 * * *'",
            ],
        )
        self.assertLess(
            text.index('"$HOUR" -ge 18'),
            text.index('"$HOUR" -ge 17'),
        )
        self.assertLess(
            text.index('"$HOUR" -ge 19'),
            text.index('"$HOUR" -ge 18'),
        )
        # 01:00 UTC is below every morning threshold, so it has to be decided
        # before the hour >= 19 / 18 / 17 cascade and before the morning card.
        self.assertLess(text.index('"$HOUR" -eq 1'), text.index('"$HOUR" -ge 19'))
        self.assertLess(text.index('"$HOUR" -eq 1'), text.index("slot=screenshot"))
        self.assertEqual(text.count("slot=pitch_clip"), 2)
        # PR #1 only retries this line. Leave it as a single install so the
        # two workflow edits merge.
        self.assertEqual(text.count("playwright install chromium --with-deps"), 1)
        self.assertNotIn("for attempt in", text)
        self.assertIn('DRY_FLAG="--dry-run"', text)
        self.assertIn("if 'pitching_summary' not in today_gens:", text)
        self.assertNotIn("pitch_clip' not in today_gens", text)
        self.assertIn("push_post_history", text)


NEWCOMB_PLAY = "d091e5d8-401d-3005-ad8b-2e9f0b5d6420"
MILLER_PLAY = "892baf72-a596-3f85-a7bb-d08cf8142910"
NEWCOMB_TWEET = "2127824571483173273"
MILLER_TWEET = "2128520142900637899"


class _TempHistory:
    """Point post history at a throwaway file. The shipped history stays put."""

    def setUp(self):
        self._old_path = post_history.HISTORY_PATH
        self._tmp = tempfile.TemporaryDirectory()
        post_history.HISTORY_PATH = Path(self._tmp.name) / "post_history.json"
        self._old_dry = main_mod.DRY_RUN
        main_mod.DRY_RUN = False
        os.environ.pop("TJSTATS_DRY_RUN", None)
        os.environ.pop("PITCHER_OVERRIDE", None)

    def tearDown(self):
        post_history.HISTORY_PATH = self._old_path
        main_mod.DRY_RUN = self._old_dry
        os.environ.pop("TJSTATS_DRY_RUN", None)
        os.environ.pop("PITCHER_OVERRIDE", None)
        self._tmp.cleanup()

    def posts(self) -> list[dict]:
        if not post_history.HISTORY_PATH.exists():
            return []
        return post_history.load_history().get("posts", [])


class PitchDedupeTests(unittest.TestCase):
    def test_play_id_and_game_pk_both_block(self):
        pitch = _pitch(play_id="abc", game_pk=42)
        self.assertTrue(is_repeat_pitch(pitch, {"abc"}))
        self.assertTrue(is_repeat_pitch(pitch, {"42:abc"}))
        self.assertFalse(is_repeat_pitch(pitch, {"99:abc"}))
        self.assertTrue(is_repeat_pitch(_pitch(play_id=""), set()))

    def test_rank_skips_a_posted_pitch_and_keeps_the_next(self):
        used_pitch = _pitch(
            play_id="already", velo=99.0, pitch_type="FF", pitch_name="4-Seam",
            ivb=16.0, arm_side=2.0, call="Swinging Strike",
        )
        fresh = _pitch(
            play_id="fresh", velo=98.0, pitch_type="FF", pitch_name="4-Seam",
            ivb=16.0, arm_side=2.0, call="Called Strike",
        )
        ordinary = _pitch(
            play_id="ordinary", velo=93.0, pitch_type="FF", pitch_name="4-Seam",
            ivb=14.0, arm_side=4.0, call="Ball",
        )
        ranked = rank_unposted([used_pitch, ordinary, fresh], {"already"})
        self.assertEqual([pitch.play_id for pitch in ranked], ["fresh"])

    def test_same_day_survives_the_pool_wrapping(self):
        arms = _arms(("A B", 1000), ("C D", 1000), ("E F", 1000), ("G H", 1000))
        rng = random.Random(1)
        wrapped = order_candidates(
            arms,
            own={p.name for p in arms},
            recent=set(),
            last_name="G H",
            rng=rng,
            same_day={"A B", "C D"},
        )
        self.assertEqual({p.name for p in wrapped}, {"E F"})

        blocked = order_candidates(
            arms,
            own={p.name for p in arms},
            recent=set(),
            last_name="G H",
            rng=rng,
            same_day={p.name for p in arms},
        )
        self.assertEqual(blocked, [])

    def test_one_arm_pool_can_still_be_used_again_on_another_day(self):
        only = _arms(("A B", 1000))
        again = order_candidates(
            only, own={"A B"}, recent=set(), last_name="A B", rng=random.Random(0),
        )
        self.assertEqual([p.name for p in again], ["A B"])
        today = order_candidates(
            only, own={"A B"}, recent=set(), last_name="A B",
            rng=random.Random(0), same_day={"A B"},
        )
        self.assertEqual(today, [])

    def test_evening_utc_timestamp_is_still_the_afternoon_et_day(self):
        # 01:00 UTC is 8 PM ET the previous date. The 1 PM ET clip (18:00 UTC)
        # and the 8 PM ET clip are one Eastern day.
        posts = [{
            "date": "2026-12-04T01:00:00",
            "generator": "pitch_clip",
            "tweet_id": "1",
            "tags": ["pitch_clip", "Tarik Skubal", "FF", "evening-play"],
        }, {
            "date": "2026-12-03T18:00:00",
            "generator": "pitch_clip",
            "tweet_id": "2",
            "tags": ["pitch_clip", "Griffin Jax", "CH", "afternoon-play"],
        }]
        self.assertEqual(et_day("2026-12-04T01:00:00"), "2026-12-03")
        self.assertEqual(et_day("2026-12-03T18:00:00"), "2026-12-03")
        self.assertEqual(
            pitchers_posted_on_et_day(posts, "2026-12-03"),
            {"Tarik Skubal", "Griffin Jax"},
        )
        self.assertEqual(pitchers_posted_on_et_day(posts, "2026-12-04"), set())


class ShippedHistoryTests(unittest.TestCase):
    """The file in git is the record. These tests only read it."""

    def test_newcomb_and_miller_clips_are_still_there(self):
        raw = (ROOT / "data" / "post_history.json").read_text()
        history = json.loads(raw)
        self.assertEqual(json.dumps(history, indent=2), raw)
        clips = [post for post in history["posts"] if post.get("generator") == "pitch_clip"]
        by_tweet = {post["tweet_id"]: post for post in clips}
        newcomb = by_tweet[NEWCOMB_TWEET]
        self.assertEqual(newcomb["tags"], [
            "pitch_clip", "Sean Newcomb", "SV", NEWCOMB_PLAY,
        ])
        self.assertTrue(newcomb["date"].startswith("2026-12-01"))
        miller = by_tweet[MILLER_TWEET]
        self.assertEqual(miller["tags"], [
            "pitch_clip", "Mason Miller", "FF", MILLER_PLAY,
        ])
        self.assertTrue(miller["date"].startswith("2026-12-03"))
        self.assertEqual(miller["date"], "2026-12-03T16:02:02.884389")

        used = posted_pitch_identities(history["posts"])
        self.assertIn(NEWCOMB_PLAY, used)
        self.assertIn(MILLER_PLAY, used)
        self.assertTrue(is_repeat_pitch(_pitch(play_id=NEWCOMB_PLAY), used))
        self.assertTrue(is_repeat_pitch(_pitch(play_id=MILLER_PLAY, game_pk=1), used))

        own, _recent, last, _same_day = exclusions_from_posts(history["posts"], "2026-12-03")
        self.assertIn("Sean Newcomb", own)
        self.assertIn("Mason Miller", own)
        self.assertEqual(last, "Mason Miller")
        # 16:02 UTC on Dec 3 is 11:02 AM ET, still Dec 3.
        self.assertIn("Mason Miller", pitchers_posted_on_et_day(history["posts"], "2026-12-03"))
        self.assertNotIn(
            "Mason Miller", pitchers_posted_on_et_day(history["posts"], "2026-12-04"),
        )
        self.assertEqual(trim_posts(history["posts"]), history["posts"])

    def test_merge_keeps_every_shipped_row_and_both_new_clips(self):
        raw = (ROOT / "data" / "post_history.json").read_text()
        remote = json.loads(raw)["posts"]
        local = json.loads(raw)["posts"]
        afternoon = {
            "date": "2026-12-04T18:05:00",
            "generator": "pitch_clip",
            "tweet_id": "afternoon-tweet",
            "tags": ["pitch_clip", "Tarik Skubal", "FF", "afternoon-play", "100"],
        }
        evening = {
            "date": "2026-12-05T01:05:00",
            "generator": "pitch_clip",
            "tweet_id": "evening-tweet",
            "tags": ["pitch_clip", "Griffin Jax", "CH", "evening-play", "200"],
        }
        merged = merge_posts(remote + [afternoon], local + [evening])
        tweets = [post["tweet_id"] for post in merged]
        self.assertEqual(tweets.count(NEWCOMB_TWEET), 1)
        self.assertEqual(tweets.count(MILLER_TWEET), 1)
        self.assertIn("afternoon-tweet", tweets)
        self.assertIn("evening-tweet", tweets)
        self.assertEqual(len(merged), len(remote) + 2)
        blank = [post for post in merged if not post.get("tweet_id")]
        self.assertEqual(
            [post["tags"] for post in blank],
            [["hitter_analysis", "hitter_analysis_jackson_chourio"]],
        )
        miller = next(post for post in merged if post["tweet_id"] == MILLER_TWEET)
        original = next(post for post in remote if post["tweet_id"] == MILLER_TWEET)
        self.assertIs(miller, original)
        self.assertTrue(merged_history_is_safe(remote, merged))
        without_miller = [post for post in merged if post.get("tweet_id") != MILLER_TWEET]
        self.assertFalse(merged_history_is_safe(remote, without_miller))
        without_chourio = [
            post for post in merged
            if (post.get("tags") or [None, None])[1] != "hitter_analysis_jackson_chourio"
        ]
        self.assertFalse(merged_history_is_safe(remote, without_chourio))

        # A claim and the tweet for that same pitch collapse into the tweet.
        reservation = {
            "date": "2026-12-04T18:04:00",
            "generator": "pitch_clip",
            "tweet_id": "",
            "tags": list(afternoon["tags"]),
        }
        collapsed = merge_posts([reservation], [afternoon])
        self.assertEqual(len(collapsed), 1)
        self.assertEqual(collapsed[0]["tweet_id"], "afternoon-tweet")
        self.assertTrue(merged_history_is_safe([reservation], collapsed))


class HistoryLockTests(_TempHistory, unittest.TestCase):
    def test_claim_then_record_is_one_row_and_a_second_claim_loses(self):
        tags = ["pitch_clip", "Griffin Jax", "CH", "play-1", "42"]
        self.assertEqual(claim_pitch_clip(tags), "ok")
        self.assertEqual(claim_pitch_clip(tags), "pitch")
        record_post("pitch_clip", "tweet-1", tags)
        posts = self.posts()
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0]["tweet_id"], "tweet-1")
        self.assertEqual(posts[0]["tags"], tags)
        # Recording again must not add a second row for the same pitch.
        record_post("pitch_clip", "tweet-2", tags)
        self.assertEqual(len(self.posts()), 1)
        self.assertEqual(self.posts()[0]["tweet_id"], "tweet-1")

    def test_same_pitcher_cannot_be_claimed_twice_today(self):
        first = ["pitch_clip", "Griffin Jax", "CH", "play-1", "42"]
        second = ["pitch_clip", "Griffin Jax", "FF", "play-2", "43"]
        other = ["pitch_clip", "Tarik Skubal", "FF", "play-3", "44"]
        self.assertEqual(claim_pitch_clip(first), "ok")
        self.assertEqual(claim_pitch_clip(second), "pitcher")
        self.assertEqual(claim_pitch_clip(other), "ok")
        self.assertEqual(
            {post["tags"][3] for post in self.posts()},
            {"play-1", "play-3"},
        )

    def test_release_drops_a_claim_and_leaves_a_posted_clip(self):
        tags = ["pitch_clip", "Griffin Jax", "CH", "play-1", "42"]
        claim_pitch_clip(tags)
        release_pitch_clip(tags)
        self.assertEqual(self.posts(), [])
        claim_pitch_clip(tags)
        record_post("pitch_clip", "tweet-1", tags)
        release_pitch_clip(tags)
        self.assertEqual(len(self.posts()), 1)
        self.assertEqual(self.posts()[0]["tweet_id"], "tweet-1")

    def test_override_may_reuse_the_pitcher_but_not_the_pitch(self):
        tags = ["pitch_clip", "Griffin Jax", "CH", "play-1", "42"]
        other = ["pitch_clip", "Griffin Jax", "FF", "play-2", "43"]
        claim_pitch_clip(tags)
        os.environ["PITCHER_OVERRIDE"] = "Griffin Jax"
        try:
            self.assertEqual(claim_pitch_clip(tags), "pitch")
            self.assertEqual(claim_pitch_clip(other), "ok")
        finally:
            os.environ.pop("PITCHER_OVERRIDE", None)

    def test_concurrent_claims_do_not_drop_or_double_book(self):
        barrier = threading.Barrier(4)
        results: list[str] = []
        lock = threading.Lock()

        def claim(tags: list[str]) -> None:
            barrier.wait()
            result = claim_pitch_clip(tags)
            with lock:
                results.append(result)

        same_a = ["pitch_clip", "A B", "FF", "same-play", "1"]
        same_b = ["pitch_clip", "A B", "FF", "same-play", "1"]
        other = ["pitch_clip", "C D", "CH", "other-play", "2"]
        third = ["pitch_clip", "E F", "SL", "third-play", "3"]
        threads = [
            threading.Thread(target=claim, args=(tags,))
            for tags in (same_a, same_b, other, third)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(results), ["ok", "ok", "ok", "pitch"])
        play_ids = [post["tags"][3] for post in self.posts()]
        self.assertEqual(sorted(play_ids), ["other-play", "same-play", "third-play"])

    def test_concurrent_records_keep_every_post(self):
        barrier = threading.Barrier(2)

        def write(tweet_id: str) -> None:
            barrier.wait()
            record_post("pitching_summary", tweet_id, ["pitching_summary", tweet_id])

        threads = [
            threading.Thread(target=write, args=(tweet_id,))
            for tweet_id in ("t0", "t1")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual({post["tweet_id"] for post in self.posts()}, {"t0", "t1"})

    def test_trim_drops_old_cards_and_keeps_old_clips(self):
        posts = []
        for i in range(12):
            posts.append({
                "date": f"2026-01-{i + 1:02d}T00:00:00",
                "generator": "pitching_summary",
                "tweet_id": f"card-{i}",
                "tags": ["pitching_summary", f"Arm {i}"],
            })
        posts.insert(0, {
            "date": "2020-01-01T00:00:00",
            "generator": "pitch_clip",
            "tweet_id": NEWCOMB_TWEET,
            "tags": ["pitch_clip", "Sean Newcomb", "SV", NEWCOMB_PLAY],
        })
        kept = trim_posts(posts, limit=5)
        self.assertEqual(
            [post["tweet_id"] for post in kept if post["generator"] == "pitching_summary"],
            [f"card-{i}" for i in range(7, 12)],
        )
        self.assertEqual(
            [post["tweet_id"] for post in kept if post["generator"] == "pitch_clip"],
            [NEWCOMB_TWEET],
        )
        # The clip stays in front, where it was, instead of being resorted.
        self.assertEqual(kept[0]["tweet_id"], NEWCOMB_TWEET)


class ClipSelectionTests(_TempHistory, unittest.TestCase):
    def _seed(self, posts: list[dict]) -> None:
        post_history.save_history({"posts": posts})

    def test_posted_pitch_is_not_downloaded_and_the_next_one_is_claimed(self):
        self._seed([{
            "date": "2026-08-01T18:00:00",
            "generator": "pitch_clip",
            "tweet_id": "old-tweet",
            "tags": ["pitch_clip", "Griffin Jax", "FF", "already-posted", "42"],
        }])
        used = _pitch(
            play_id="already-posted", velo=99.0, pitch_type="FF", pitch_name="4-Seam",
            ivb=16.0, arm_side=2.0, call="Swinging Strike", game_pk=42,
        )
        fresh = _pitch(
            play_id="fresh-play", velo=98.0, pitch_type="FF", pitch_name="4-Seam",
            ivb=16.0, arm_side=2.0, call="Called Strike", game_pk=42,
        )
        downloaded: list[str] = []

        def fake_download(play_id: str, filename: str) -> Path:
            downloaded.append(play_id)
            return Path("/tmp/pitch-clip-test.mp4")

        with mock.patch("src.content.pitch_clip.fetch_game_log", return_value=[("2026-09-01", 42)]), \
             mock.patch("src.content.pitch_clip.fetch_pbp", return_value={"allPlays": []}), \
             mock.patch("src.content.pitch_clip.pitches_in_game", return_value=[used, fresh]), \
             mock.patch("src.content.pitch_clip.download_play_clip", side_effect=fake_download):
            content = _clip_for_pitcher(
                Pitcher("Griffin Jax", 643377, 900),
                2026,
                date(2026, 12, 3),
                False,
                random.Random(0),
            )
        self.assertIsNotNone(content)
        assert content is not None
        self.assertEqual(downloaded, ["fresh-play"])
        self.assertEqual(content.tags[3], "fresh-play")
        self.assertEqual(content.tags[4], "42")
        play_ids = [post["tags"][3] for post in self.posts()]
        self.assertEqual(play_ids, ["already-posted", "fresh-play"])
        self.assertEqual(self.posts()[0]["tweet_id"], "old-tweet")
        self.assertEqual(self.posts()[1]["tweet_id"], "")

    def test_same_pitcher_today_is_not_opened(self):
        self._seed([{
            "date": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
            "generator": "pitch_clip",
            "tweet_id": "today-tweet",
            "tags": ["pitch_clip", "Griffin Jax", "FF", "already-today"],
        }])
        fetch = mock.patch("src.content.pitch_clip.fetch_game_log")
        with fetch as fetch_log:
            content = _clip_for_pitcher(
                Pitcher("Griffin Jax", 643377, 900),
                2026,
                date(2026, 12, 3),
                False,
                random.Random(0),
            )
        self.assertIsNone(content)
        fetch_log.assert_not_called()
        self.assertEqual(len(self.posts()), 1)

    def test_dry_run_does_not_claim(self):
        fresh = _pitch(
            play_id="dry-play", velo=99.0, pitch_type="FF", pitch_name="4-Seam",
            ivb=16.0, arm_side=2.0, call="Swinging Strike",
        )
        os.environ["TJSTATS_DRY_RUN"] = "1"
        with mock.patch("src.content.pitch_clip.fetch_game_log", return_value=[("2026-09-01", 7)]), \
             mock.patch("src.content.pitch_clip.fetch_pbp", return_value={"allPlays": []}), \
             mock.patch("src.content.pitch_clip.pitches_in_game", return_value=[fresh]), \
             mock.patch("src.content.pitch_clip.download_play_clip", return_value=Path("/tmp/x.mp4")):
            content = _clip_for_pitcher(
                Pitcher("Griffin Jax", 643377, 900),
                2026, date(2026, 12, 3), False, random.Random(0),
            )
        self.assertEqual(content.tags[3], "dry-play")
        self.assertEqual(self.posts(), [])


class PublishClaimTests(_TempHistory, unittest.IsolatedAsyncioTestCase):
    async def test_a_failed_post_releases_the_claim(self):
        tags = ["pitch_clip", "Griffin Jax", "CH", "play-1", "42"]

        class Gen:
            name = "pitch_clip"

            async def generate(self):
                claim_pitch_clip(tags)
                return PostContent(text="Griffin Jax, Nasty 90mph Changeup.", tags=tags)

        with mock.patch("src.main.poster.post_text", side_effect=RuntimeError("x down")):
            with self.assertRaises(RuntimeError):
                await _generate_and_post(Gen())
        self.assertEqual(self.posts(), [])

    async def test_a_successful_post_fills_in_the_tweet_id(self):
        tags = ["pitch_clip", "Griffin Jax", "CH", "play-1", "42"]

        class Gen:
            name = "pitch_clip"

            async def generate(self):
                claim_pitch_clip(tags)
                return PostContent(text="Griffin Jax, Nasty 90mph Changeup.", tags=tags)

        with mock.patch("src.main.poster.post_text", return_value="tweet-9"):
            await _generate_and_post(Gen())
        posts = self.posts()
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0]["tweet_id"], "tweet-9")
        self.assertEqual(posts[0]["tags"], tags)


if __name__ == "__main__":
    unittest.main()
