from __future__ import annotations

from rvt.endpointing import EndpointConfig, Endpointer, SpeechStart, TurnEnd

FRAME = 320  # 20 ms


def frame(value: int) -> bytes:
    return bytes([value % 256]) * (FRAME * 2)


def make(**cfg) -> Endpointer:
    base = {
        "min_speech_ms": 100,
        "hangover_ms": 200,
        "pre_roll_ms": 100,
        "max_turn_ms": 1000,
        "tail_ms": 60,
    }
    base.update(cfg)
    return Endpointer(FRAME, EndpointConfig(**base))


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def tick(self) -> float:
        self.t += 0.02
        return self.t


def feed(ep: Endpointer, probs: list[float], clock: Clock, start: int = 0):
    """(frame index, event) for every event."""
    out = []
    for i, p in enumerate(probs):
        for event in ep.push(frame(start + i), p, clock.tick()):
            out.append((i, event))
    return out


def test_speech_start_after_min_speech_ms():
    ep, clock = make(), Clock()
    got = feed(ep, [1.0] * 8, clock)
    assert got == [(4, SpeechStart(1))]  # 5 frames x 20 ms = 100 ms


def test_turn_end_after_hangover():
    ep, clock = make(), Clock()
    got = feed(ep, [1.0] * 10 + [0.0] * 12, clock)
    ends = [(i, e) for i, e in got if isinstance(e, TurnEnd)]
    assert len(ends) == 1
    index, end = ends[0]
    assert index == 10 + 9  # 10th silent frame: 200 ms of hangover
    assert end.turn == 1 and not end.forced
    assert end.speech_ms == 200
    assert ep.next_turn == 2 and not ep.in_turn


def test_speech_end_at_is_last_voiced_frame_time():
    ep, clock = make(), Clock()
    times = []
    end = None
    for i, p in enumerate([1.0] * 10 + [0.0] * 10):
        now = clock.tick()
        times.append(now)
        for e in ep.push(frame(i), p, now):
            if isinstance(e, TurnEnd):
                end = e
    assert end is not None
    assert end.speech_end_at == times[9]
    assert end.endpoint_at == times[19]
    assert round((end.endpoint_at - end.speech_end_at) * 1000) == 200


def test_short_noise_is_dropped():
    ep, clock = make(), Clock()
    got = feed(ep, [1.0, 1.0] + [0.0] * 15, clock)
    assert got == []
    assert ep.next_turn == 1 and not ep.in_turn
    # A real turn afterwards is still turn 1.
    got = feed(ep, [1.0] * 6 + [0.0] * 10, clock)
    assert [type(e) for _, e in got] == [SpeechStart, TurnEnd]
    assert got[1][1].turn == 1


def test_max_turn_cuts_long_speech():
    ep, clock = make(max_turn_ms=1000), Clock()
    got = feed(ep, [1.0] * 60, clock)
    ends = [(i, e) for i, e in got if isinstance(e, TurnEnd)]
    assert ends[0][0] == 49  # 50 frames x 20 ms
    assert ends[0][1].forced
    # Speech goes on: a new turn starts.
    assert any(isinstance(e, SpeechStart) and e.turn == 2 for _, e in got)


def test_force_end():
    ep, clock = make(), Clock()
    assert ep.force_end(clock.tick()) is None  # no turn
    feed(ep, [1.0] * 2, clock)
    assert ep.force_end(clock.tick()) is None  # not confirmed yet
    feed(ep, [1.0] * 5, clock)
    end = ep.force_end(clock.tick())
    assert isinstance(end, TurnEnd) and end.forced and end.turn == 1
    assert ep.force_end(clock.tick()) is None


def test_pre_roll_and_tail_are_included():
    ep, clock = make(pre_roll_ms=100, tail_ms=60), Clock()
    # 8 silent frames with distinct contents; the last 5 are the pre-roll.
    feed(ep, [0.0] * 8, clock, start=1)
    got = feed(ep, [1.0] * 6 + [0.0] * 10, clock, start=50)
    end = next(e for _, e in got if isinstance(e, TurnEnd))
    chunks = [end.pcm[i : i + FRAME * 2] for i in range(0, len(end.pcm), FRAME * 2)]
    firsts = [c[0] for c in chunks]
    assert firsts[:5] == [4, 5, 6, 7, 8]  # pre-roll
    assert firsts[5:11] == [50, 51, 52, 53, 54, 55]  # speech
    assert firsts[11:] == [56, 57, 58]  # 60 ms tail
    assert Endpointer.samples(end.pcm) == 14 * FRAME


def test_hysteresis_keeps_a_confirmed_turn_alive():
    ep, clock = make(), Clock()
    # Once confirmed, 0.4 (>= threshold - 0.15) still counts as speech.
    got = feed(ep, [1.0] * 6 + [0.4] * 20 + [0.0] * 10, clock)
    end = next(e for _, e in got if isinstance(e, TurnEnd))
    assert end.speech_ms == (6 + 20) * 20
