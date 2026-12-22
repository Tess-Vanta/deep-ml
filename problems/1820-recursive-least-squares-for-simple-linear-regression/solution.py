import numpy as np

def online_simple_regression(xs, ys):
    # return (N, 2) array of (w0, w1) after each point
    res = []
    n = 0
    mx = my = cxx = cxy = 0.0   # means of x, y; centred sums Σ(x-x̄)², Σ(x-x̄)(y-ȳ)
    for x, y in zip(xs, ys):
        n += 1
        dx = x - mx              # deviation from the OLD mean of x
        mx += dx / n             # update mean of x
        my += (y - my) / n       # update mean of y
        cxx += dx * (x - mx)     # old deviation × new deviation
        cxy += dx * (y - my)     # old x deviation × new y deviation

        w1 = cxy / cxx if cxx > 1e-12 else 0.0
        w0 = my - w1 * mx
        res.append([w0, w1])
    return np.array(res)