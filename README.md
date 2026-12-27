# arima-lite

AR(p) fitted on a d-th differenced series, which is ARIMA(p, d, 0): differencing removes trend, the
autoregressive coefficients come from least squares on the lagged values, and the forecast is integrated
back up through the same difference levels. There is no moving-average term, which is why the name says
lite.

## Layout

```
arima/model.py      difference, integrate_back, fit_ar, forecast_ar, forecast
tests/test_model.py round trips, coefficient recovery on synthetic AR(1) and AR(2), forecast behaviour, errors
demo.py             AR(2) fitted and forecast against a holdout, plus a random walk with drift
```

## Run it

```
python3 -m pytest -q
python3 demo.py
```

## Real output

```
AR(2) on 300 synthetic points, true coefficients 0.6 and -0.25
  fitted   [0.551, -0.25]  constant -0.025
  in-sample R^2 0.244  residual sd 1.038

20-step-ahead forecast on a held-out tail
  first 5 forecasts [-0.34, -0.01, 0.06, 0.01, -0.04]
  actual            [-1.09, -0.35, 0.67, 0.67, -0.14]
  RMSE AR(2) 0.843   RMSE last value 1.096

random walk with drift 0.3, differenced once before fitting
  AR(1) on the differences: phi -0.065  constant 0.400
  last value 125.04, 10-step forecast 128.86, drift over 10 steps 4.00
```

Tests:

```
.......                                                                  [100%]
7 passed in 0.01s
```

## What the numbers say

- On 300 synthetic points from an AR(2) with coefficients 0.6 and -0.25, the fit recovers 0.551 and -0.250.
  The second coefficient is almost exact; the first is off by 0.05, which is what one sample of this length
  gives you.
- The in-sample R^2 is only 0.244, and that is honest rather than disappointing: the series is mostly
  innovation noise, so most of the variance is unexplainable by its own lags. A high R^2 here would mean
  the generator was wrong.
- On the 20-step holdout the AR(2) forecast has RMSE 0.843 against 1.096 for repeating the last value, so
  the lags carry real information.
- On a random walk with drift 0.3, differencing once and fitting AR(1) gives a constant of 0.400 and an
  autoregressive coefficient near zero (-0.065), which is the right answer: a random walk's differences
  are noise around the drift, so the forecast is the last value plus the drift, 125.04 to 128.86 over ten
  steps.

## Limits

- No MA term and no maximum likelihood. Coefficients are conditional least squares, so they will not match
  `statsmodels` exactly, and the standard errors and information criteria that come with an ML fit are
  absent.
- No order selection. You choose p and d; there is no AIC, no unit-root test, no automatic differencing.
- Normal equations are solved directly, which squares the condition number. For long series or
  near-collinear lags, a QR decomposition would be the right tool.
- No confidence intervals on the forecast. The point forecast is all you get, and multi-step errors compound
  silently.
- `integrate_back` takes the *first* value at each difference level, while `forecast` needs the *last* one;
  the two are separate code paths and the docstring says which is which. My first version of the test used
  the last values for `integrate_back` and failed, which is how the distinction got documented.
