"""Fit an AR(2) on a synthetic series, forecast a holdout, and compare with the last-value baseline."""
import math
import random

from arima import difference, fit_ar, forecast

rng = random.Random(0)
phi = (0.6, -0.25)
series = [0.0, 0.0]
for _ in range(300):
    series.append(phi[0] * series[-1] + phi[1] * series[-2] + rng.gauss(0, 1))

train, test = series[:-20], series[-20:]
model = fit_ar(train, order=2)
print("AR(2) on 300 synthetic points, true coefficients 0.6 and -0.25")
print(f"  fitted   {[round(value, 3) for value in model['phi']]}  constant {model['constant']:.3f}")
print(f"  in-sample R^2 {model['r_squared']:.3f}  residual sd {model['residual_sd']:.3f}")

prediction = forecast(train, order=2, differences=0, steps=20)["forecast"]
rmse = math.sqrt(sum((p - a) ** 2 for p, a in zip(prediction, test)) / len(test))
naive = [train[-1]] * 20
naive_rmse = math.sqrt(sum((p - a) ** 2 for p, a in zip(naive, test)) / len(test))
print()
print("20-step-ahead forecast on a held-out tail")
print(f"  first 5 forecasts {[round(value, 2) for value in prediction[:5]]}")
print(f"  actual            {[round(value, 2) for value in test[:5]]}")
print(f"  RMSE AR(2) {rmse:.3f}   RMSE last value {naive_rmse:.3f}")

rng = random.Random(4)
walk = [50.0]
for _ in range(200):
    walk.append(walk[-1] + 0.3 + rng.gauss(0, 1))
level = difference(walk, 1)
differenced_model = fit_ar(level, order=1)
walk_forecast = forecast(walk, order=1, differences=1, steps=10)["forecast"]
print()
print("random walk with drift 0.3, differenced once before fitting")
print(f"  AR(1) on the differences: phi {differenced_model['phi'][0]:.3f}  constant {differenced_model['constant']:.3f}")
print(f"  last value {walk[-1]:.2f}, 10-step forecast {walk_forecast[-1]:.2f}, drift over 10 steps {10 * differenced_model['constant']:.2f}")
