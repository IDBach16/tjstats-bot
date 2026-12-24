"""403 handling for X posts. No network, and nothing is posted.

The cases are the captions from the failed daily-post runs: a short hitter
card that names @TJStats, and a longer pitching note that may not. X accepted
the same @TJStats hitter caption on a later day, so the first attempt still
sends the original text. The retry is the uncertain-cause fallback.
"""

import json
import os
import unittest
from unittest import mock

os.environ.setdefault("X_API_KEY", "dry-run")
os.environ.setdefault("X_API_SECRET", "dry-run")
os.environ.setdefault("X_ACCESS_TOKEN", "dry-run")
os.environ.setdefault("X_ACCESS_TOKEN_SECRET", "dry-run")
os.environ.setdefault("X_BEARER_TOKEN", "dry-run")
os.environ.setdefault("PITCH_PROFILER_API_KEY", "dry-run")

import tweepy  # noqa: E402

from src.poster import (  # noqa: E402
    QuotaExhausted,
    _create_tweet,
    _fallback_caption,
    _texts_match,
)

# Dec 14 19:00 UTC run 49367230454. The log line is text[:80], which ends
# inside "#Statcast"; the successful Jared Young post the day before has this
# same ending, and Brady House's Dec 13 post is the same template.
LARNACH = (
    "Trevor Larnach Hitter Analysis — Swing+ 102.3\n"
    "\n"
    "xwOBA 0.327.\n"
    "\n"
    "@TJStats #MLB #Statcast"
)
HOUSE = (
    "Brady House Hitter Analysis — Swing+ 102.3\n"
    "\n"
    "xwOBA 0.333.\n"
    "\n"
    "@TJStats #MLB #Statcast"
)


def _http_error(status: int, payload: dict, reason: str):
    response = mock.Mock()
    response.status_code = status
    response.reason = reason
    response.text = json.dumps(payload)
    response.json.return_value = payload
    response.headers = {"x-transaction-id": "txn-403"}
    if status == 403:
        return tweepy.Forbidden(response)
    return tweepy.HTTPException(response)


class FallbackCaptionTests(unittest.TestCase):
    def test_hitter_card_drops_only_the_mention(self):
        revised = _fallback_caption(LARNACH)
        self.assertNotIn("@", revised)
        self.assertIn("TJStats #MLB #Statcast", revised)
        self.assertIn("Trevor Larnach Hitter Analysis — Swing+ 102.3", revised)
        self.assertIn("xwOBA 0.327.", revised)
        self.assertLessEqual(len(revised), 280)

    def test_two_mentions_both_become_plain_handles(self):
        text = "No game yesterday.\n\n@TJStats @PitchProfiler #Reds #MLB"
        self.assertEqual(
            _fallback_caption(text),
            "No game yesterday.\n\nTJStats PitchProfiler #Reds #MLB",
        )

    def test_no_mention_gets_a_tag_and_stays_within_280(self):
        text = "A" * 270
        revised = _fallback_caption(text)
        self.assertTrue(revised.endswith(" (TJStats)"))
        self.assertLessEqual(len(revised), 280)
        self.assertNotEqual(revised, text)

    def test_long_note_is_not_cut_to_280_when_the_mention_is_removed(self):
        # DL Hall's Dec 14 post was a note (317 characters) and it went up.
        text = ("His changeup misses bats. " * 12).rstrip() + "\n\n@TJStats #MLB #Statcast"
        self.assertGreater(len(text), 280)
        revised = _fallback_caption(text)
        self.assertGreater(len(revised), 280)
        self.assertNotIn("@", revised)
        self.assertIn("TJStats #MLB #Statcast", revised)

    def test_email_like_text_is_not_treated_as_a_mention(self):
        text = "Mail the card to desk@tjstats.example today"
        self.assertEqual(_fallback_caption(text), text + " (TJStats)")


class TextMatchTests(unittest.TestCase):
    def test_exact_hitter_caption_matches_including_a_tco_link(self):
        returned = LARNACH + " https://t.co/qOsIHokYbf"
        self.assertTrue(_texts_match(returned, LARNACH))

    def test_a_different_hitter_on_the_same_template_does_not_match(self):
        # Dec 13 Brady House posted. Dec 14 Trevor Larnach 403'd. Same Swing+
        # and the same @TJStats line; the names differ, so it is not a duplicate.
        self.assertFalse(_texts_match(HOUSE, LARNACH))

    def test_truncated_note_text_matches_the_full_caption(self):
        full = "A 94.8 mph fastball " + ("still misses bats. " * 20)
        visible = full[:240]
        self.assertGreaterEqual(len(visible), 200)
        self.assertTrue(_texts_match(visible, full))

    def test_short_prefix_does_not_match(self):
        self.assertFalse(_texts_match("Trevor Larnach", LARNACH))


class CreateTweetTests(unittest.TestCase):
    def setUp(self):
        self._pause = mock.patch("src.poster._RETRY_PAUSE_SECONDS", 0)
        self._pause.start()
        self.client = mock.Mock()
        self.client.get_me.return_value = mock.Mock(data=mock.Mock(id="1252631997207457793"))
        self.client.get_users_tweets.return_value = mock.Mock(data=[])

    def tearDown(self):
        self._pause.stop()

    def test_success_posts_the_original_caption_and_does_not_read_the_timeline(self):
        self.client.create_tweet.return_value = mock.Mock(data={"id": "1"})
        result = _create_tweet(self.client, text=LARNACH, media_ids=["m1"])
        self.assertEqual(result.data["id"], "1")
        self.client.create_tweet.assert_called_once_with(text=LARNACH, media_ids=["m1"])
        self.client.get_me.assert_not_called()

    def test_bare_403_is_logged_and_retried_once_with_the_same_media(self):
        # The Actions traceback is exactly "403 Forbidden": tweepy found no
        # detail. The body still has to land in the log.
        payload = {"title": "Forbidden", "status": 403, "type": "about:blank"}
        self.assertEqual(str(_http_error(403, payload, "Forbidden")), "403 Forbidden")
        refused = _http_error(403, payload, "Forbidden")
        self.client.create_tweet.side_effect = [
            refused,
            mock.Mock(data={"id": "2"}),
        ]
        with self.assertLogs("src.poster", level="ERROR") as logs:
            result = _create_tweet(self.client, text=LARNACH, media_ids=["2132551786707795968"])
        self.assertEqual(result.data["id"], "2")
        self.assertEqual(self.client.create_tweet.call_count, 2)
        first, second = self.client.create_tweet.call_args_list
        self.assertEqual(first.kwargs["text"], LARNACH)
        self.assertEqual(first.kwargs["media_ids"], ["2132551786707795968"])
        self.assertEqual(second.kwargs["text"], _fallback_caption(LARNACH))
        self.assertEqual(second.kwargs["media_ids"], ["2132551786707795968"])
        self.assertNotIn("@", second.kwargs["text"])
        joined = "\n".join(logs.output)
        self.assertIn("txn-403", joined)
        self.assertIn("about:blank", joined)
        self.client.get_users_tweets.assert_called_once()

    def test_duplicate_detail_retries_with_different_text(self):
        payload = {
            "title": "Forbidden",
            "detail": "You are not allowed to create a Tweet with duplicate content.",
            "status": 403,
            "type": "about:blank",
        }
        self.client.create_tweet.side_effect = [
            _http_error(403, payload, "Forbidden"),
            mock.Mock(data={"id": "3"}),
        ]
        text = "A 94.8 mph fastball thrown 58% of the time still misses bats."
        with self.assertLogs("src.poster", level="ERROR") as logs:
            result = _create_tweet(self.client, text=text, media_ids=["m"])
        self.assertEqual(result.data["id"], "3")
        retry_text = self.client.create_tweet.call_args_list[1].kwargs["text"]
        self.assertNotEqual(retry_text, text)
        self.assertIn("duplicate content", "\n".join(logs.output))

    def test_recent_identical_post_is_reused_and_not_sent_again(self):
        live = mock.Mock()
        live.id = "2131464447113736702"
        live.text = LARNACH + " https://t.co/qOsIHokYbf"
        live.note_tweet = None
        self.client.get_users_tweets.return_value = mock.Mock(data=[live])
        self.client.create_tweet.side_effect = _http_error(
            403,
            {"title": "Forbidden", "status": 403},
            "Forbidden",
        )
        result = _create_tweet(self.client, text=LARNACH, media_ids=["m"])
        self.assertEqual(result.data["id"], "2131464447113736702")
        self.client.create_tweet.assert_called_once()

    def test_a_different_recent_post_does_not_block_the_retry(self):
        other = mock.Mock()
        other.id = "2132189344593047874"
        other.text = HOUSE
        other.note_tweet = None
        self.client.get_users_tweets.return_value = mock.Mock(data=[other])
        self.client.create_tweet.side_effect = [
            _http_error(403, {"title": "Forbidden", "status": 403}, "Forbidden"),
            mock.Mock(data={"id": "4"}),
        ]
        result = _create_tweet(self.client, text=LARNACH, media_ids=["m"])
        self.assertEqual(result.data["id"], "4")
        self.assertEqual(self.client.create_tweet.call_count, 2)

    def test_suspended_account_is_not_retried(self):
        payload = {
            "title": "Forbidden",
            "detail": "Your account is suspended and is not permitted to access this feature.",
            "status": 403,
        }
        self.client.create_tweet.side_effect = _http_error(403, payload, "Forbidden")
        with self.assertLogs("src.poster", level="ERROR"):
            with self.assertRaises(tweepy.Forbidden):
                _create_tweet(self.client, text=LARNACH, media_ids=["m"])
        self.client.create_tweet.assert_called_once()
        self.client.get_me.assert_not_called()

    def test_payment_required_is_not_retried(self):
        payload = {"title": "Payment Required", "detail": "Credits depleted.", "status": 402}
        self.client.create_tweet.side_effect = _http_error(402, payload, "Payment Required")
        with self.assertLogs("src.poster", level="ERROR"):
            with self.assertRaises(QuotaExhausted):
                _create_tweet(self.client, text=LARNACH)
        self.client.create_tweet.assert_called_once()
        self.client.get_me.assert_not_called()

    def test_second_403_is_raised_after_the_one_retry(self):
        err = _http_error(403, {"title": "Forbidden", "status": 403}, "Forbidden")
        self.client.create_tweet.side_effect = [err, err]
        with self.assertLogs("src.poster", level="ERROR"):
            with self.assertRaises(tweepy.Forbidden):
                _create_tweet(self.client, text=LARNACH, media_ids=["m"])
        self.assertEqual(self.client.create_tweet.call_count, 2)

    def test_timeline_read_failure_still_retries_once(self):
        self.client.get_me.side_effect = tweepy.Forbidden(
            _http_error(403, {"title": "Forbidden", "status": 403}, "Forbidden").response
        )
        self.client.create_tweet.side_effect = [
            _http_error(403, {"title": "Forbidden", "status": 403}, "Forbidden"),
            mock.Mock(data={"id": "5"}),
        ]
        with self.assertLogs("src.poster", level="WARNING"):
            result = _create_tweet(self.client, text="No mention here, just the take.")
        self.assertEqual(result.data["id"], "5")
        retry = self.client.create_tweet.call_args.kwargs["text"]
        self.assertTrue(retry.endswith(" (TJStats)"))


if __name__ == "__main__":
    unittest.main()
