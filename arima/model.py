"""AR(p) fitted on a d-th differenced series: ARIMA(p, d, 0), with no moving-average term.

Differencing removes trend, the AR coefficients are fitted by least squares on the lagged values, and
the forecast is integrated back up through the same difference levels. There is no MA part and no
maximum-likelihood estimation, so the coefficients are conditional least squares: fine for a first
forecast, not what statsmodels would give you.
"""
from __future__ import annotations


def difference(series, order: int = 1):
    if order < 0:
        raise ValueError("order must be non-negative")
    values = [float(value) for value in series]
    for _ in range(order):
        if len(values) < 2:
            raise ValueError("series is too short to difference")
        values = [later - earlier for earlier, later in zip(values, values[1:])]
    return values


def integrate_back(differenced, initial, order: int = 1):
    """Undo `order` rounds of differencing.

    `initial` holds the first value of the series, then the first value of each successive difference:
    for order 2 that is [series[0], difference(series, 1)[0]]. Rebuilding forward from the end of a
    series needs the last value at each level instead, which is what `forecast` does.
    """
    values = [float(value) for value in differenced]
    starts = [float(value) for value in initial]
    if order < 1:
        raise ValueError("order must be at least 1")
    if len(starts) != order:
        raise ValueError("need one starting value per difference order")
    for level in range(order - 1, -1, -1):
        rebuilt = [starts[level]]
        for delta in values:
            rebuilt.append(rebuilt[-1] + delta)
        values = rebuilt
    return values


def _solve(matrix, vector):
    size = len(matrix)
    work = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(work[row][column]))
        if abs(work[pivot][column]) < 1e-12:
            raise ValueError("normal equations are singular; the series carries no signal at this order")
        work[column], work[pivot] = work[pivot], work[column]
        for row in range(column + 1, size):
            factor = work[row][column] / work[column][column]
            if factor:
                for k in range(column, size + 1):
                    work[row][k] -= factor * work[column][k]
    answer = [0.0] * size
    for row in range(size - 1, -1, -1):
        total = work[row][size] - sum(work[row][k] * answer[k] for k in range(row + 1, size))
        answer[row] = total / work[row][row]
    return answer


def _least_squares(rows, targets):
    width = len(rows[0])
    normal = [[sum(row[i] * row[j] for row in rows) for j in range(width)] for i in range(width)]
    rhs = [sum(row[i] * target for row, target in zip(rows, targets)) for i in range(width)]
    return _solve(normal, rhs)


def fit_ar(series, order: int = 1, include_constant: bool = True):
    if order < 1:
        raise ValueError("order must be at least 1")
    values = [float(value) for value in series]
    if len(values) < order + 2:
        raise ValueError("series is too short for that order")
    rows, targets = [], []
    for index in range(order, len(values)):
        row = [values[index - lag] for lag in range(1, order + 1)]
        if include_constant:
            row.append(1.0)
        rows.append(row)
        targets.append(values[index])
    coefficients = _least_squares(rows, targets)
    phi = coefficients[:order]
    constant = coefficients[order] if include_constant else 0.0
    residuals = [target - sum(a * b for a, b in zip(row, coefficients)) for row, target in zip(rows, targets)]
    squared = sum(value * value for value in residuals)
    mean = sum(targets) / len(targets)
    total = sum((value - mean) ** 2 for value in targets)
    return {
        "phi": phi,
        "constant": constant,
        "order": order,
        "include_constant": include_constant,
        "r_squared": 1 - squared / total if total else 0.0,
        "residual_sd": (squared / len(residuals)) ** 0.5,
    }


def forecast_ar(phi, constant, history, steps: int = 1):
    if steps < 1:
        raise ValueError("steps must be at least 1")
    values = [float(value) for value in history]
    if len(values) < len(phi):
        raise ValueError("history is shorter than the model order")
    out = []
    for _ in range(steps):
        prediction = constant + sum(phi[i] * values[-1 - i] for i in range(len(phi)))
        out.append(prediction)
        values.append(prediction)
    return out


def forecast(series, order: int = 1, differences: int = 0, steps: int = 1, include_constant: bool = True):
    """Fit on the differenced series, then put the forecast back on the original scale."""
    values = [float(value) for value in series]
    level = difference(values, differences) if differences else values
    model = fit_ar(level, order, include_constant)
    path = forecast_ar(model["phi"], model["constant"], level, steps)
    for depth in range(differences - 1, -1, -1):
        anchor = (difference(values, depth) if depth else values)[-1]
        rebuilt = [anchor]
        for delta in path:
            rebuilt.append(rebuilt[-1] + delta)
        path = rebuilt[1:]
    return {"model": model, "forecast": path}
