from ufuk.live import JUMPED, NORMAL, SILENT, Replay

X0, Y0 = 600_000.0, 6_200_000.0


def messages(count=61, step=10):
    """Doğuya 10 m/s giden bir yük gemisi."""
    return [(1, i * step, X0 + i * step * 10, Y0, 10.0, 0.0, "Cargo") for i in range(count)]


def test_only_messages_up_to_now_are_used():
    replay = Replay(messages(), start=0, warmup=0)
    replay.advance(100)
    assert replay.next == 11
    assert not replay.finished


def test_ship_keeps_moving_between_messages():
    replay = Replay(messages(), start=0, warmup=600)
    before = replay.ships()[0]
    replay.advance(60)
    after = replay.ships()[0]
    assert after[1] > before[1]
    assert after[5] > before[5]


def test_silent_ship_is_marked_then_removed():
    replay = Replay(messages(), start=0, warmup=600)
    assert replay.ships()[0][7] == NORMAL
    replay.advance(11 * 60)
    assert replay.ships()[0][7] == SILENT
    replay.advance(20 * 60)
    assert replay.ships() == []


def test_jump_is_reported_and_marked():
    data = messages()
    data.insert(31, (1, 305, X0 + 90_000, Y0, 10.0, 0.0, "Cargo"))
    replay = Replay(data, start=0, warmup=0)
    jumps = replay.advance(400)
    assert [j[2] for j in jumps] == ["sıçrama"]
    assert replay.ships()[0][7] == JUMPED


def test_eastbound_course_is_about_90_degrees():
    course = Replay(messages(), start=0).ships()[0][4]
    assert 88 <= course <= 93
