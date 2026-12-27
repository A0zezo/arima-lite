import random

import pytest

from arima import difference, fit_ar, forecast, forecast_ar, integrate_back


def test_difference_and_integrate_round_trip():
    series = [1.0, 3.0, 6.0, 10.0, 15.0]
    first = difference(series, 1)
    assert first == [2.0, 3.0, 4.0, 5.0]
    assert integrate_back(first, [series[0]], 1) == series
    second = difference(series, 2)
    assert second == [1.0, 1.0, 1.0]
    assert integrate_back(second, [series[0], first[0]], 2) == series


def test_differencing_twice_kills_a_line():
    line = [3.0 * i + 7 for i in range(10)]
    assert all(value == pytest.approx(0.0) for value in difference(line, 2))


def test_ar1_coefficient_is_recovered():
    rng = random.Random(0)
    series = [0.0]
    for _ in range(800):
        series.append(0.7 * series[-1] + rng.gauss(0, 1))
    model = fit_ar(series, order=1)
    assert model["phi"][0] == pytest.approx(0.7, abs=0.1)


def test_ar2_coefficients_are_close():
    rng = random.Random(3)
    series = [0.0, 0.0]
    for _ in range(1200):
        series.append(0.5 * series[-1] - 0.2 * series[-2] + rng.gauss(0, 1))
    model = fit_ar(series, order=2)
    assert model["phi"][0] == pytest.approx(0.5, abs=0.12)
    assert model["phi"][1] == pytest.approx(-0.2, abs=0.12)


def test_random_walk_forecast_stays_near_the_last_value():
    rng = random.Random(7)
    series = [100.0]
    for _ in range(300):
        series.append(series[-1] + rng.gauss(0, 1))
    result = forecast(series, order=1, differences=1, steps=5)
    assert len(result["forecast"]) == 5
    assert result["forecast"][0] == pytest.approx(series[-1], abs=2.0)


def test_forecast_uses_its_own_predictions():
    path = forecast_ar([0.5], 0.0, [100.0], steps=4)
    assert path == pytest.approx([50.0, 25.0, 12.5, 6.25])


def test_validation():
    with pytest.raises(ValueError):
        difference([1.0], 1)
    with pytest.raises(ValueError):
        difference([1.0, 2.0], -1)
    with pytest.raises(ValueError):
        fit_ar([1.0, 2.0], order=0)
    with pytest.raises(ValueError):
        fit_ar([1.0, 2.0, 3.0], order=5)
    with pytest.raises(ValueError):
        forecast_ar([0.5], 0.0, [], steps=1)
    with pytest.raises(ValueError):
        forecast_ar([0.5], 0.0, [1.0], steps=0)
    with pytest.raises(ValueError):
        integrate_back([1.0], [1.0, 2.0], 1)
