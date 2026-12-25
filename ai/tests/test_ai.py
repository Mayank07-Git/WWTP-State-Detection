"""
Tests for the AI scripts, on tiny invented data.  Run them with:  python -m pytest ai
"""
import numpy as np
import pandas as pd
from ai_autoencoder import POINTS, cycle_shapes, fingerprint, train_autoencoder
from ai_common import Som
from ai_early_warning import find_peaks, make_inputs, peak_ahead, score
from ai_plant_model import DAY, PlantModel, lane_table
from ai_states import find_states, usefulness

LANES = ["bl1", "bl2"]


def fake_plant(days=2):
    """Invented minutes: 60 min air on, 60 min off. NH4 falls while the air is on and rises while it is off."""
    index = pd.date_range("2025-10-01", periods=days * 1440, freq="1min", tz="UTC")
    minute = np.arange(len(index))
    on = (minute // 60) % 2 == 0
    inside = minute % 60
    plant = {"inflow": 200 + 50 * np.sin(minute / 229), "inflow_nh4": 40.0}
    for lane in LANES:
        plant |= {f"{lane}_phase": np.where(on, 1, 2), f"{lane}_air": np.where(on, 2000.0, 0.0),
                  f"{lane}_nh4": np.where(on, 2 - inside / 60, 1 + inside / 60),
                  f"{lane}_no3": np.where(on, 4 + inside / 60, 5 - inside / 60),
                  f"{lane}_o2": np.where(on, 2.0, 0.0), f"{lane}_o2_set": 2.0, f"{lane}_temp": 15.0}
    return pd.DataFrame(plant, index=index)


def tank(values):
    return pd.Series(values, pd.date_range("2025-10-01", periods=len(values), freq="10min", tz="UTC"), dtype=float)


def test_the_ai_never_sees_the_future():
    # change everything after 12:00: the inputs up to 12:00 must stay exactly the same
    plant = fake_plant()
    changed = plant.copy()
    noon = pd.Timestamp("2025-10-01 12:00", tz="UTC")
    changed.loc[changed.index > noon] = 999.0
    before, _ = make_inputs(plant)
    after, _ = make_inputs(changed)
    pd.testing.assert_frame_equal(before.loc[:noon], after.loc[:noon])


def test_the_answer_is_yes_only_in_the_two_hours_before_a_peak():
    answer, known = peak_ahead(tank([1.0] * 20 + [3.0] + [1.0] * 20))
    assert answer[known].to_numpy().nonzero()[0].tolist() == list(range(8, 20))      # 12 steps of 10 minutes


def test_one_long_peak_is_counted_once():
    level = tank([1.0] * 30 + [3.0, 1.0, 3.0] + [1.0] * 30 + [3.0])
    assert find_peaks(level).tolist() == [level.index[30], level.index[63]]


def test_a_warning_counts_only_when_it_comes_early_enough():
    level = tank([1.0] * 30 + [3.0] * 3 + [1.0] * 30)
    peaks = find_peaks(level)
    early, late = level * 0, level * 0
    early.iloc[24] = 1                               # 60 minutes before the peak
    late.iloc[29] = 1                                # only 10 minutes before
    assert score(early, 0.5, level, peaks)[0] == 1
    assert score(early, 0.5, level, peaks)[2] == [60]
    assert score(late, 0.5, level, peaks)[0] == 0


def test_som_puts_different_states_on_different_neurons():
    rng = np.random.default_rng(0)
    low, high = rng.normal(0, 0.1, (100, 3)), rng.normal(5, 0.1, (100, 3))
    som = Som(size=3).fit(np.vstack([low, high]))
    assert not set(som.winner(low)) & set(som.winner(high))


def test_every_cycle_gets_the_same_size():
    plant = fake_plant()
    start = plant.index[[0, 120]]
    cycles = pd.DataFrame({"lane": ["bl1", "bl2"], "start": start, "length_min": [120, 90], "on_min": [60, 60]})
    shapes = cycle_shapes(cycles, plant)
    assert shapes.shape == (2, 4 * 2 * POINTS)
    assert (shapes[:, :POINTS] == 2000).all() and (shapes[:, POINTS:2 * POINTS] == 0).all()     # air on, then off


def test_a_strange_cycle_is_copied_badly():
    rng = np.random.default_rng(0)
    shape = np.sin(np.linspace(0, 2 * np.pi, 30))
    normal = shape * rng.uniform(0.5, 1.5, (600, 1)) + rng.normal(0, 0.05, (600, 30))
    net = train_autoencoder(normal)

    def error(x):
        return ((x - net.predict(x)) ** 2).mean()

    assert error(-1.5 * normal[:50]) > 5 * error(normal[:50])                        # upside down = never seen
    assert fingerprint(net, normal).shape == (600, 4)


def test_the_plant_model_learns_that_air_lowers_nh4():
    # The air must switch at irregular times here. From a plant that ALWAYS runs 60/60 nobody can learn what more air does.
    plant = fake_plant(days=20)
    on = np.repeat(np.random.default_rng(0).random(20 * 48) < 0.5, 30)               # a new choice every 30 minutes
    nh4 = np.empty(len(on))
    level = 1.5
    for i, air in enumerate(on):
        level = np.clip(level + (-0.02 if air else 0.02), 0.1, 5)
        nh4[i] = level
    plant["bl1_air"], plant["bl1_nh4"] = np.where(on, 2000.0, 0.0), nh4
    x, y = lane_table(plant, "bl1")
    model = PlantModel(networks=1, rounds=1).fit([(x, y)], plant.index[-1])
    day = x.to_numpy()[None, DAY:2 * DAY + 1]
    much_air, volume = model.simulate(day, [1, 1, 1, 0])
    little_air, less = model.simulate(day, [1, 0, 0, 0])
    assert much_air[:, 8:, 0].mean() < little_air[:, 8:, 0].mean() - 0.5
    assert volume[0] > less[0]


def test_all_methods_find_four_clear_states():
    rng = np.random.default_rng(0)
    centre = np.array([[0, 0, 0], [9, 0, 0], [0, 9, 0], [9, 9, 9]])
    truth = np.repeat(range(4), 100)
    numbers = centre[truth] + rng.normal(0, 0.3, (400, 3))
    learn = np.arange(400) % 2 == 0                                                  # half of the rows of every state
    for method, scores in [("som", None), ("som", 2), ("kmeans", None), ("kmeans", 2)]:
        state = find_states(numbers, learn, method, scores)
        assert len(set(zip(truth, state))) == 4                                      # one state number per real group


def test_usefulness_is_one_for_a_perfect_state_and_zero_for_a_useless_one():
    state = np.tile([0, 1], 100)
    learn = np.arange(200) < 100
    assert usefulness(state, state * 2.0, learn) == 1
    assert abs(usefulness(state * 0, state * 2.0, learn)) < 0.01
