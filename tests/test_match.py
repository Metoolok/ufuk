import numpy as np

from ufuk.evaluate_detector import match, overlap

SHIP = np.array([[0.0, 0.0, 10.0, 10.0]])


def test_overlap_of_half_shifted_box_is_one_third():
    assert np.isclose(overlap(np.array([5.0, 0.0, 15.0, 10.0]), SHIP)[0], 1 / 3)


def test_second_box_on_same_ship_is_false_alarm():
    boxes = np.array([[0.0, 0.0, 10.0, 9.0], [0.0, 0.0, 10.0, 10.0]])
    correct, found = match(boxes, np.array([0.6, 0.9]), SHIP)
    assert correct.tolist() == [False, True]
    assert found.tolist() == [0.9]


def test_missed_ship_gets_zero():
    correct, found = match(np.empty((0, 4)), np.empty(0), SHIP)
    assert len(correct) == 0 and found.tolist() == [0]
