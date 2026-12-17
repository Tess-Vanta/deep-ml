def best_slope(xs, ys):
    # xs, ys: the points, point i is (xs[i], ys[i])
    # return the slope of the line y = slope * x that fits them best
    xy, xx = 0, 0
    for x, y in zip(xs, ys):
        xy += x * y 
        xx += x * x
    if xx == 0:
        return 0.0
    return xy/xx