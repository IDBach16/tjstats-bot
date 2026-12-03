"""Post history file: locked updates, pitch-clip retention, and a race-free push.

``data/post_history.json`` is the record of what has already gone out. The
daily workflow checks the file out, appends one post, and pushes it back.
Two runs can do that at the same time (the 1 PM clip and a manual dispatch,
or the evening clip starting while the afternoon job is still pushing), so
a plain read-modify-write both drops entries and lets the second run pick
a pitch the first run already took.

This module is imported by the workflow's commit step. It must not import
``config``: that module reads the X API keys at import, and the commit step
does not have them.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    """Naive UTC timestamp, same shape as the history file's existing dates."""
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

ROOT_DIR = Path(__file__).resolve().parent.parent
HISTORY_PATH = ROOT_DIR / "data" / "post_history.json"

# How many non-clip posts to keep. THIS IS THE REAL CEILING ON
# DE-DUPLICATION for every generator except the pitch clip -- a generator
# cannot avoid repeating someone it can no longer see.
#
# It was 200. At the old ~3.4 posts/day that was 58 days of memory, which is
# how Mookie Betts got posted seven times between July and September: the
# pool had hundreds of hitters in it, but the bot could only remember the
# last two months.
#
# Sizing it: 1000 entries covers well over a season of the card and thread
# posts. Cost is a few hundred KB of JSON, committed by the workflow.
#
# Pitch-clip rows are NOT trimmed. A dropped play id would be posted again,
# and the clip slot is supposed to never repeat a pitch. Two clips a day is
# a few hundred rows a year; keeping them all is the whole point.
#
# If the schedule speeds up again, raise this: the number that matters is
# ENTRIES / POSTS-PER-DAY >= the days it takes to exhaust the pool.
HISTORY_LIMIT = 1000

_thread_lock = threading.RLock()
_lock_depth = 0
_lock_fd: object | None = None


@contextmanager
def history_lock():
    """Exclusive lock around a read-modify-write of the history file.

    Reentrant in the thread that already holds it. Other threads in this
    process wait on the reentrant lock; other processes wait on ``flock``.
    The kernel drops the flock if this process dies, so a killed run cannot
    leave the next one stuck.
    """
    global _lock_depth, _lock_fd
    with _thread_lock:
        if _lock_depth == 0:
            HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
            lock_path = HISTORY_PATH.with_name(HISTORY_PATH.name + ".lock")
            _lock_fd = open(lock_path, "a+")
            fcntl.flock(_lock_fd, fcntl.LOCK_EX)
        _lock_depth += 1
        try:
            yield
        finally:
            _lock_depth -= 1
            if _lock_depth == 0 and _lock_fd is not None:
                fd = _lock_fd
                _lock_fd = None
                fcntl.flock(fd, fcntl.LOCK_UN)
                fd.close()


def load_history() -> dict:
    if HISTORY_PATH.exists():
        return json.loads(HISTORY_PATH.read_text())
    return {"posts": []}


def save_history(data: dict) -> None:
    """Atomically replace the history file. Readers see the old file or the new one."""
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2)
    tmp = HISTORY_PATH.with_name(HISTORY_PATH.name + ".tmp")
    tmp.write_text(payload)
    os.replace(tmp, HISTORY_PATH)


def pitch_clip_play_id(entry: dict) -> str:
    """Stable clip id stored on a pitch_clip row: the Stats API ``playId``.

    Tags are ``[pitch_clip, pitcher, pitch type, play id, game_pk]``. Older
    rows (Sean Newcomb, Mason Miller) have no game_pk; the play id alone is
    already unique. ``game_pk`` is tags[4] when we have it.
    """
    if entry.get("generator") != "pitch_clip":
        return ""
    tags = entry.get("tags") or []
    if len(tags) > 3 and tags[3]:
        return str(tags[3])
    return ""


def trim_posts(posts: list, limit: int | None = None) -> list:
    """Keep every pitch clip, and the most recent ``limit`` other posts."""
    if limit is None:
        limit = HISTORY_LIMIT
    others = [post for post in posts if post.get("generator") != "pitch_clip"]
    if len(others) <= limit:
        return list(posts)
    drop = {id(post) for post in others[: len(others) - limit]}
    return [post for post in posts if id(post) not in drop]


def record_post(generator_name: str, tweet_id: str, tags: list[str]) -> None:
    """Append a post, or fill in the tweet id on a pitch the clip slot already claimed.

    The claim is written before the tweet goes out so a second process sees
    it. This is the follow-up that stores the real tweet id on that row
    instead of appending a second one. An already-recorded play id is left
    alone, so a retried run cannot duplicate it.
    """
    with history_lock():
        history = load_history()
        posts = history.setdefault("posts", [])
        now = _utc_now_iso()
        if generator_name == "pitch_clip" and len(tags) > 3 and tags[3]:
            play_id = str(tags[3])
            for entry in reversed(posts):
                if pitch_clip_play_id(entry) != play_id:
                    continue
                if entry.get("tweet_id"):
                    log.info(
                        "Pitch clip %s already recorded as tweet %s",
                        play_id,
                        entry.get("tweet_id"),
                    )
                    return
                entry["tweet_id"] = tweet_id
                entry["date"] = now
                entry["tags"] = list(tags)
                save_history(history)
                log.info("Recorded pitch clip %s (%s)", tweet_id, play_id)
                return
        posts.append({
            "date": now,
            "generator": generator_name,
            "tweet_id": tweet_id,
            "tags": list(tags),
        })
        history["posts"] = trim_posts(posts)
        save_history(history)
        log.info("Recorded post %s from %s", tweet_id, generator_name)


def was_recently_posted(tag: str, lookback: int = 7) -> bool:
    """Check if a tag appeared in the last `lookback` posts."""
    with history_lock():
        history = load_history()
    recent = history.get("posts", [])[-lookback:]
    for entry in recent:
        if tag in entry.get("tags", []):
            return True
    return False


def recent_generator_tags(
    generator_name: str, index: int = 1, lookback: int | None = None
) -> set[str]:
    """Return the tag values at position ``index`` for recent posts from a
    given generator — e.g. every featured player name (tags[1]) the
    ``draft_prospect`` generator has already posted, for cross-run
    de-duplication so it doesn't repeat the same prospect."""
    if lookback is None:
        lookback = HISTORY_LIMIT
    with history_lock():
        history = load_history()
    recent = history.get("posts", [])[-lookback:]
    out: set[str] = set()
    for entry in recent:
        if entry.get("generator") != generator_name:
            continue
        tags = entry.get("tags", [])
        if len(tags) > index and tags[index]:
            out.add(tags[index])
    return out


def merge_posts(remote_posts: list, local_posts: list) -> list:
    """Union two history lists. Remote rows are kept as-is.

    A pitch-clip reservation (empty tweet id) collapses into the real tweet
    for the same play id. Two different tweet ids are both kept: if a race
    did post twice, the record of both tweets stays, and the play id still
    blocks a third post.
    """
    merged: list = []
    seen_tweets: set[str] = set()
    seen_raw: set[str] = set()
    reserved_at: dict[str, int] = {}

    def consider(entry: dict) -> None:
        tweet_id = entry.get("tweet_id") or ""
        play_id = pitch_clip_play_id(entry)
        if tweet_id:
            if tweet_id in seen_tweets:
                return
            seen_tweets.add(tweet_id)
            if play_id and play_id in reserved_at:
                merged[reserved_at.pop(play_id)] = entry
                return
            merged.append(entry)
            return
        if play_id:
            if play_id in reserved_at:
                return
            for existing in merged:
                if pitch_clip_play_id(existing) == play_id and (existing.get("tweet_id") or ""):
                    return
            reserved_at[play_id] = len(merged)
            merged.append(entry)
            return
        # One hitter card is stored with a blank tweet id. Both sides of a
        # merge have that same row; matching on the row keeps it once.
        raw = json.dumps(entry, sort_keys=True)
        if raw in seen_raw:
            return
        seen_raw.add(raw)
        merged.append(entry)

    for entry in remote_posts:
        consider(entry)
    for entry in local_posts:
        consider(entry)
    return merged


def merged_history_is_safe(remote_posts: list, merged: list) -> bool:
    """True when the merge kept every posted pitch and every non-clip still in window.

    Pitch-clip rows are never allowed to disappear, reservation or tweet.
    Other generators may fall off ``HISTORY_LIMIT``, and only the oldest
    ones: while the file is under that limit, every remote tweet id stays.
    """
    merged_ids = {post.get("tweet_id") for post in merged if post.get("tweet_id")}
    merged_plays = {pitch_clip_play_id(post) for post in merged if pitch_clip_play_id(post)}
    merged_raw = {
        json.dumps(post, sort_keys=True)
        for post in merged
        if not post.get("tweet_id") and not pitch_clip_play_id(post)
    }
    remote_clip_tweets = {
        post.get("tweet_id")
        for post in remote_posts
        if pitch_clip_play_id(post) and post.get("tweet_id")
    }
    remote_plays = {pitch_clip_play_id(post) for post in remote_posts if pitch_clip_play_id(post)}
    if not remote_clip_tweets <= merged_ids or not remote_plays <= merged_plays:
        return False
    for post in remote_posts:
        if post.get("tweet_id") or pitch_clip_play_id(post):
            continue
        if json.dumps(post, sort_keys=True) not in merged_raw:
            return False
    others = [post for post in remote_posts if post.get("generator") != "pitch_clip"]
    if len(others) <= HISTORY_LIMIT:
        kept = others
    else:
        kept = others[-HISTORY_LIMIT:]
    kept_ids = {post.get("tweet_id") for post in kept if post.get("tweet_id")}
    return kept_ids <= merged_ids


def _git(args: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=check,
    )


def read_ref_posts(ref: str) -> list | None:
    """Posts stored at ``ref:data/post_history.json``. None when the ref has none."""
    shown = _git(["git", "show", f"{ref}:data/post_history.json"])
    if shown.returncode != 0:
        log.warning("Could not read %s post history: %s", ref, shown.stderr.strip())
        return None
    try:
        return json.loads(shown.stdout).get("posts", [])
    except json.JSONDecodeError:
        log.warning("Post history at %s was not JSON", ref, exc_info=True)
        return None


def refresh_from_origin(ref: str = "origin/master") -> bool:
    """Fold ``ref``'s history into the working file. Returns True if it changed.

    Called at the start of a pitch-clip run on Actions, after checkout and
    the dependency install. A clip that finished and pushed during that
    install has to be visible before this run picks a pitch.
    """
    fetched = _git(["git", "fetch", "origin", "master"])
    if fetched.returncode != 0:
        log.warning("git fetch origin master failed: %s", fetched.stderr.strip())
        return False
    remote_posts = read_ref_posts(ref)
    if remote_posts is None:
        return False
    with history_lock():
        history = load_history()
        merged = trim_posts(merge_posts(remote_posts, history.get("posts", [])))
        if not merged_history_is_safe(remote_posts, merged):
            log.warning("Refusing to refresh post history: merge would drop entries")
            return False
        if merged == history.get("posts", []):
            return False
        save_history({"posts": merged})
        return True


def push_post_history(retries: int = 5) -> None:
    """Commit the local history onto the latest ``origin/master`` and push it.

    The file is merged in memory, then the branch is moved to
    ``origin/master`` and the merged file is committed there. A push that
    loses the race fetches again and merges with whatever landed. Existing
    tweet ids are never dropped: an unsafe merge is not pushed.
    """
    _git(["git", "config", "user.name", "tjstats-bot"])
    _git(["git", "config", "user.email", "bot@tjstats.local"])
    for attempt in range(retries):
        fetched = _git(["git", "fetch", "origin", "master"])
        if fetched.returncode != 0:
            print(f"Warning: git fetch failed: {fetched.stderr.strip()}")
        remote_posts = read_ref_posts("origin/master")
        if remote_posts is None:
            print("Warning: could not read origin/master post history, skipping")
            return
        local_posts = load_history().get("posts", [])
        merged = trim_posts(merge_posts(remote_posts, local_posts))
        if not merged_history_is_safe(remote_posts, merged):
            print("Warning: refusing to push post history that would drop existing entries")
            return
        if merged == remote_posts:
            print("No post history changes")
            return
        reset = _git(["git", "reset", "--hard", "origin/master"])
        if reset.returncode != 0:
            print(f"Warning: git reset failed: {reset.stderr.strip()}")
            return
        save_history({"posts": merged})
        _git(["git", "add", "data/post_history.json"])
        diff = _git(["git", "diff", "--cached", "--quiet"])
        if diff.returncode == 0:
            print("No post history changes")
            return
        commit = _git(["git", "commit", "-m", "Update post history [skip ci]"])
        if commit.returncode != 0:
            print(f"Warning: git commit failed, skipping\n{commit.stderr.strip()}")
            return
        push = _git(["git", "push"])
        if push.returncode == 0:
            return
        print(f"Push raced, retrying history merge ({attempt + 1})")
        time.sleep(2 * (attempt + 1))
    print("Warning: git push failed (transient error), skipping")
