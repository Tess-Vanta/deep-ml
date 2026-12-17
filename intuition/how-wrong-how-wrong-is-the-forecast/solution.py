def wrongness(forecast, actual):
    # forecast, actual: temperatures, one per day
    # return how wrong the forecast was (0 = perfect)
    res = 0 
    for i in range(len(forecast)):
        res += (forecast[i] - actual[i]) ** 2
    return res/len(forecast)
