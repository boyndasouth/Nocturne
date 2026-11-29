"""POST /remember: a transcript as episodes, one per exchange, with repeat detection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from app.agents.episode_writer import Turn, episode_key, group_turns

NOW = datetime(2026, 3, 1, 12, tzinfo=UTC)


def test_one_episode_per_exchange_like_a_chat_turn():
    g = group_turns(
        [
            Turn("system", "You are a helpful bot."),
            Turn("assistant", "Hi! How can I help?"),  # before the user says anything
            Turn("user", "I live in Austin."),
            Turn("assistant", "Nice city [M2]."),
            Turn("tool", '{"weather": "sunny"}'),
            Turn("assistant", "It's sunny there."),
            Turn("user", "Actually I moved to Dallas."),
            Turn("user", "Last week."),  # consecutive user turns: one exchange
        ],
        now=NOW,
        session_id=None,
    )
    assert [e.content for e in g.episodes] == [
        "User: I live in Austin.\nAssistant: Nice city.\n\nIt's sunny there.",
        "User: Actually I moved to Dallas.\nLast week.",
    ]
    assert g.skipped == 3
    assert all(e.ext_key is None for e in g.episodes)  # no session: no repeat detection


def test_untimed_turns_keep_their_order_timed_ones_keep_their_time():
    t = NOW - timedelta(days=2)
    g = group_turns(
        [Turn("user", "a"), Turn("user", "b", t), Turn("assistant", "ok"), Turn("user", "c")],
        now=NOW,
        session_id="s",
    )
    # "a" then "b" are one exchange that started untimed; "c" is the next one
    assert [e.occurred_at for e in g.episodes] == [NOW, NOW + timedelta(milliseconds=1)]
    g = group_turns([Turn("user", "b", t), Turn("user", "c")], now=NOW, session_id="s")
    assert g.episodes[0].occurred_at == t


def test_repeat_keys_ignore_position_but_not_session_or_time():
    full = group_turns(
        [Turn("user", "hi"), Turn("assistant", "hello"), Turn("user", "I'm Sam")],
        now=NOW,
        session_id="s1",
    )
    latest = group_turns([Turn("user", "I'm Sam")], now=NOW + timedelta(hours=1), session_id="s1")
    assert latest.episodes[0].ext_key == full.episodes[1].ext_key  # sent alone later: a repeat
    other = group_turns([Turn("user", "I'm Sam")], now=NOW, session_id="s2")
    assert other.episodes[0].ext_key != full.episodes[1].ext_key
    assert episode_key("s1", "User: x", NOW) != episode_key("s1", "User: x", None)
