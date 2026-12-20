import math

def shadow(arrow, direction):
    # arrow, direction: [across, up], e.g. [3, 4] and [1, 0]
    # return how far the arrow's shadow reaches along the direction
    # (negative if it falls backward)
    b = 1 if direction[0] else 0
    a = 1 if direction[1] else 0
    pq = (b * arrow[0] + a * arrow[1]) / math.sqrt(a ** 2 + b ** 2)
    hyp = math.sqrt(arrow[0] ** 2 + arrow[1] ** 2)

    return pq