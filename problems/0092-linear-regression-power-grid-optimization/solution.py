import math
import numpy as np

PI = 3.14159

def power_grid_forecast(consumption_data):
    # 1) Subtract the daily fluctuation (10 * sin(2π * i / 10)) from each data point.
    # 2) Perform linear regression on the detrended data.
    # 3) Predict day 15's base consumption.
    # 4) Add the day 15 fluctuation back.
    # 5) Round, then add a 5% safety margin (rounded up).
    # 6) Return the final integer.
    n_samples = len(consumption_data)
    days = np.arange(1, n_samples + 1)
    y = np.array(consumption_data, dtype=float) - 10 * np.sin(2 * PI * days / 10)
    
    W, b = 0.0, 0.0
    n_iters, lr = 10000, 0.01
    for _ in range(n_iters):
        y_pred = days * W + b
        error = y_pred - y
        dW = (2 / n_samples) * (days @ error)
        db = (2 / n_samples) * sum(error)
        W -= lr * dW
        b -= lr * db

    y_day15 = 15 * W + b + 10 * np.sin(2 * PI * 15 / 10)
    y_day15 = np.round(y_day15)
    y_day15 = np.ceil(y_day15 * 1.05)

    return y_day15