"""Pitch-clip selection, caption, season, and schedule wiring.

The network path (Savant board, play-by-play, the clip itself) is what
``python -m src.main --dry-run --generator pitch_clip`` exercises. These
tests cover the decisions that path is built on, without posting and
without fetching.
"""

import os
import random
import unittest
from datetime import date
from pathlib import Path

# config.py reads the X keys at import. The tests never post.
os.environ.setdefault("X_API_KEY", "dry-run")
os.environ.setdefault("X_API_SECRET", "dry-run")
os.environ.setdefault("X_ACCESS_TOKEN", "dry-run")
os.environ.setdefault("X_ACCESS_TOKEN_SECRET", "dry-run")
os.environ.setdefault("X_BEARER_TOKEN", "dry-run")
os.environ.setdefault("PITCH_PROFILER_API_KEY", "dry-run")

from src.content.pitch_clip import (  # noqa: E402
    Pitch,
    Pitcher,
    apply_floor,
    arm_side_inches,
    candidate_season,
    choose_floor,
    choose_pool_source,
    format_caption,
    games_to_sample,
    is_player_name,
    notable_reasons,
    order_candidates,
    pitches_in_game,
    score_pitch,
)
from src.main import _by_name  # noqa: E402
from src.scheduler import GENERATORS, SCHEDULE  # noqa: E402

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
        self.assertIn("- pitch_clip", text)
        self.assertLess(
            text.index('"$HOUR" -ge 18'),
            text.index('"$HOUR" -ge 17'),
        )
        self.assertLess(
            text.index('"$HOUR" -ge 19'),
            text.index('"$HOUR" -ge 18'),
        )
        # PR #1 only retries this line. Leave it as a single install so the
        # two workflow edits merge.
        self.assertEqual(text.count("playwright install chromium --with-deps"), 1)
        self.assertNotIn("for attempt in", text)
        self.assertIn('DRY_FLAG="--dry-run"', text)
        self.assertIn("if 'pitching_summary' not in today_gens:", text)
        self.assertNotIn("pitch_clip' not in today_gens", text)


if __name__ == "__main__":
    unittest.main()
