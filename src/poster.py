"""X/Twitter posting via tweepy (v1.1 media upload + v2 tweet creation)."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import tweepy

from .config import (
    X_API_KEY,
    X_API_SECRET,
    X_ACCESS_TOKEN,
    X_ACCESS_TOKEN_SECRET,
    X_BEARER_TOKEN,
)

log = logging.getLogger(__name__)

# A refused create comes back in a few dozen milliseconds; a pause lets a
# transient edge rejection clear before the one retry. Tests set this to 0.
_RETRY_PAUSE_SECONDS = 3
# Only a post from this attempt counts as "already live". Yesterday's copy of
# the same hitter card must not suppress today's retry.
_RECENT_POST_WINDOW = timedelta(minutes=15)

_MENTION_RE = re.compile(r"(?<![\w@])@([A-Za-z0-9_]{1,15})")
_TCO_RE = re.compile(r"https://t\.co/\w+")
_WS_RE = re.compile(r"\s+")

# These 403s are about the app or the account, not this caption. A rewritten
# post fails the same way, so retrying would only spend another write.
_PERMANENT_403_MARKERS = (
    "suspended",
    "client-not-enrolled",
    "client-forbidden",
    "lacks required access",
)


class QuotaExhausted(RuntimeError):
    """X rejected the write because the API plan is out of posting credits (HTTP 402).

    Retrying inside the same run cannot help — every further write fails the same
    way — so callers should abandon the run rather than leave a half-posted thread.
    """


class _AlreadyPosted:
    """create_tweet-shaped result for a post that is already on the timeline."""

    def __init__(self, tweet_id: str):
        self.data = {"id": tweet_id}


def _status(exc: tweepy.HTTPException) -> int | None:
    return getattr(getattr(exc, "response", None), "status_code", None)


def _response_text(exc: tweepy.HTTPException) -> str:
    response = getattr(exc, "response", None)
    if response is None:
        return ""
    try:
        text = response.text
    except Exception:
        return ""
    return text if isinstance(text, str) else ""


def _transaction_id(exc: tweepy.HTTPException) -> str:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    try:
        return headers.get("x-transaction-id") or headers.get("X-Transaction-Id") or ""
    except Exception:
        return ""


def _log_x_http_error(exc: tweepy.HTTPException) -> None:
    """Log the body tweepy drops when X sends a 403 with no `detail`.

    The daily-post failures surface as ``tweepy.errors.Forbidden: 403 Forbidden``
    and nothing else. That string is what tweepy builds when the body has no
    ``errors`` entry and no ``detail``, so the raw body is the only way to tell
    a duplicate-content refusal from a mention block or an empty edge 403.
    """
    body = _response_text(exc)
    log.error(
        "X API HTTP %s transaction=%s codes=%s messages=%s body=%s",
        _status(exc),
        _transaction_id(exc) or "-",
        list(getattr(exc, "api_codes", None) or []),
        list(getattr(exc, "api_messages", None) or []),
        body[:4000] or "(empty)",
    )


def _forbidden_is_permanent(exc: tweepy.HTTPException) -> bool:
    blob = " ".join(getattr(exc, "api_messages", None) or [])
    blob = f"{blob}\n{_response_text(exc)}".lower()
    return any(marker in blob for marker in _PERMANENT_403_MARKERS)


def _fallback_caption(text: str) -> str:
    """One alternate caption after X refuses the original.

    The refusal is not specific to @mentions: the same ``@TJStats`` line posts
    successfully on other runs. Removing the @ still changes the text, which
    is what a duplicate-content 403 requires, and it also covers the
    programmatic-mention 403 X has applied to self-serve apps. When there is
    no mention, a short tag makes the retry a different string. A caption
    that already fits in 280 stays inside 280; a longer note is only
    shortened by the removed @.
    """
    rewritten = _MENTION_RE.sub(r"\1", text)
    if rewritten != text:
        return rewritten
    suffix = " (TJStats)"
    if len(text) <= 280 and len(text) + len(suffix) > 280:
        return text[: 280 - len(suffix)].rstrip() + suffix
    return text.rstrip() + suffix


def _normalize_post_text(text: str) -> str:
    return _WS_RE.sub(" ", _TCO_RE.sub("", text)).strip()


def _tweet_full_text(tweet) -> str:
    """Full post text, including a long note when `text` is the truncated copy."""
    note = getattr(tweet, "note_tweet", None)
    if isinstance(note, dict) and note.get("text"):
        return note["text"]
    note_text = getattr(note, "text", None)
    if isinstance(note_text, str) and note_text:
        return note_text
    data = getattr(tweet, "data", None)
    if isinstance(data, dict):
        raw_note = data.get("note_tweet")
        if isinstance(raw_note, dict) and raw_note.get("text"):
            return raw_note["text"]
        if isinstance(data.get("text"), str):
            return data["text"]
    text = getattr(tweet, "text", None)
    return text if isinstance(text, str) else ""


def _texts_match(posted: str, attempted: str) -> bool:
    posted_n = _normalize_post_text(posted)
    attempted_n = _normalize_post_text(attempted)
    if not posted_n or not attempted_n:
        return False
    if posted_n == attempted_n:
        return True
    # A note tweet's standard `text` field is the first ~277 characters.
    return len(posted_n) >= 200 and attempted_n.startswith(posted_n)


def _find_existing_tweet(client: tweepy.Client, text: str) -> str | None:
    """Return a tweet id if this exact text landed in the last few minutes.

    A 403 on create means X refused the write (the Dec 10 Jared Young caption
    was not on the account until the next day's successful post). The read is
    the guard for the other case: a refusal reported after the post committed,
    where a rewritten retry would be a second post.
    """
    since = datetime.now(timezone.utc) - _RECENT_POST_WINDOW
    try:
        me = client.get_me(user_auth=True)
        user_id = getattr(getattr(me, "data", None), "id", None)
        if not user_id:
            return None
        recent = client.get_users_tweets(
            user_id,
            max_results=5,
            start_time=since.strftime("%Y-%m-%dT%H:%M:%SZ"),
            tweet_fields=["created_at", "text", "note_tweet"],
            exclude=["retweets"],
            user_auth=True,
        )
    except Exception:
        log.warning("Could not read recent posts before a 403 retry", exc_info=True)
        return None
    for tweet in getattr(recent, "data", None) or []:
        if not _texts_match(_tweet_full_text(tweet), text):
            continue
        tweet_id = str(getattr(tweet, "id", "") or "")
        if tweet_id:
            log.warning(
                "X returned 403 but this text is already posted as %s; not posting again",
                tweet_id,
            )
            return tweet_id
    return None


def _quota_exhausted() -> QuotaExhausted:
    return QuotaExhausted(
        "X API returned 402 Payment Required (credits depleted) — "
        "the developer account is out of posting credits."
    )


def _create_tweet(client: tweepy.Client, **kwargs):
    """Create a post, and on a retryable 403 try one revised caption.

    The first attempt sends the caption unchanged. Most daily posts succeed
    that way. The failures are intermittent: the same caption X refuses
    (including ``@TJStats``) is accepted on a later attempt, and the exception
    text carries no reason. A single rewrite — mentions removed, or a short
    tag if there was no mention — is the fallback. The media id from the
    upload that already succeeded is reused, so a retry does not upload again.
    """
    try:
        return client.create_tweet(**kwargs)
    except tweepy.HTTPException as exc:
        _log_x_http_error(exc)
        status = _status(exc)
        if status == 402:
            raise _quota_exhausted() from exc
        if status != 403 or _forbidden_is_permanent(exc):
            raise
        original = kwargs.get("text") or ""
        if not original.strip():
            raise
        existing = _find_existing_tweet(client, original)
        if existing:
            return _AlreadyPosted(existing)
        revised = _fallback_caption(original)
        if revised == original:
            raise
        log.warning(
            "X refused the post (403). Retrying once with a revised caption: %s",
            revised[:160].replace("\n", " "),
        )
        if _RETRY_PAUSE_SECONDS > 0:
            time.sleep(_RETRY_PAUSE_SECONDS)
        try:
            return client.create_tweet(**{**kwargs, "text": revised})
        except tweepy.HTTPException as retry_exc:
            _log_x_http_error(retry_exc)
            if _status(retry_exc) == 402:
                raise _quota_exhausted() from retry_exc
            raise


def _get_v1_api() -> tweepy.API:
    """OAuth 1.0a for media upload (v1.1 endpoint)."""
    auth = tweepy.OAuth1UserHandler(
        X_API_KEY, X_API_SECRET, X_ACCESS_TOKEN, X_ACCESS_TOKEN_SECRET
    )
    return tweepy.API(auth)


def _get_v2_client() -> tweepy.Client:
    """OAuth 2.0 Bearer + user context for tweet creation (v2 endpoint)."""
    return tweepy.Client(
        bearer_token=X_BEARER_TOKEN,
        consumer_key=X_API_KEY,
        consumer_secret=X_API_SECRET,
        access_token=X_ACCESS_TOKEN,
        access_token_secret=X_ACCESS_TOKEN_SECRET,
    )


def post_text(text: str) -> str:
    """Post a text-only tweet. Returns the tweet ID."""
    client = _get_v2_client()
    resp = _create_tweet(client, text=text)
    tweet_id = resp.data["id"]
    log.info("Posted text tweet %s", tweet_id)
    return tweet_id


def post_with_image(text: str, image_path: Path | str, alt_text: str = "") -> str:
    """Upload image via v1.1, then post tweet via v2. Returns tweet ID."""
    v1 = _get_v1_api()
    media = v1.media_upload(filename=str(image_path))
    if alt_text:
        v1.create_media_metadata(media.media_id, alt_text=alt_text)
    log.info("Uploaded media %s (%s)", media.media_id, image_path)

    client = _get_v2_client()
    resp = _create_tweet(client, text=text, media_ids=[media.media_id])
    tweet_id = resp.data["id"]
    log.info("Posted image tweet %s", tweet_id)
    return tweet_id


def post_reply(
    text: str,
    in_reply_to: str,
    image_path: Path | str | None = None,
    alt_text: str = "",
) -> str:
    """Post a reply tweet. Returns the reply tweet ID."""
    media_ids = None
    if image_path:
        v1 = _get_v1_api()
        media = v1.media_upload(filename=str(image_path))
        if alt_text:
            v1.create_media_metadata(media.media_id, alt_text=alt_text)
        media_ids = [media.media_id]

    client = _get_v2_client()
    kwargs: dict = {"text": text, "in_reply_to_tweet_id": in_reply_to}
    if media_ids:
        kwargs["media_ids"] = media_ids
    resp = _create_tweet(client, **kwargs)
    tweet_id = resp.data["id"]
    log.info("Posted reply tweet %s (in reply to %s)", tweet_id, in_reply_to)
    return tweet_id


def post_video_reply(in_reply_to: str, video_path: Path | str, text: str = "") -> str:
    """Upload video via v1.1 chunked upload and reply to a tweet. Returns reply tweet ID."""
    v1 = _get_v1_api()
    media = v1.chunked_upload(
        filename=str(video_path),
        media_category="tweet_video",
    )
    log.info("Uploaded video %s (%s)", media.media_id, video_path)

    client = _get_v2_client()
    resp = _create_tweet(
        client,
        text=text,
        media_ids=[media.media_id],
        in_reply_to_tweet_id=in_reply_to,
    )
    tweet_id = resp.data["id"]
    log.info("Posted video reply %s (in reply to %s)", tweet_id, in_reply_to)
    return tweet_id


def post_with_video(text: str, video_path: Path | str) -> str:
    """Upload video via v1.1 chunked upload, then post tweet via v2. Returns tweet ID."""
    v1 = _get_v1_api()
    media = v1.chunked_upload(
        filename=str(video_path),
        media_category="tweet_video",
    )
    log.info("Uploaded video %s (%s)", media.media_id, video_path)

    client = _get_v2_client()
    resp = _create_tweet(client, text=text, media_ids=[media.media_id])
    tweet_id = resp.data["id"]
    log.info("Posted video tweet %s", tweet_id)
    return tweet_id
