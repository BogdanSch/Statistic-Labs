import math
from typing import Final

DATA_FILE_PATH: Final[str] = "./data/data.txt"

def parseData() -> list[int]:
    data = []

    with open(DATA_FILE_PATH, 'r') as f:
        for line in f.readlines():
            data.append(int(line.strip()))

    return data

def calculateAverage(data: list[int]) -> float:
    total: int = 0
    for number in data:
        total += number

    return total / len(data)

def calculateVariance(data: list[int]) -> float:
    total: float = 0
    average: float = calculateAverage(data)

    for number in data:
        total += (number - average) ** 2

    return total / (len(data) - 1)

def calculateStandardDeviation(data: list[int]) -> float:
    variance: float = calculateVariance(data)
    return math.sqrt(variance)

def calculateMedian(data: list[int]) -> float:
    data.sort()
    n = len(data)

    if n % 2 == 0:
        res = (data[n // 2 - 1] + data[n // 2]) / 2
    else:
        res = data[n // 2]

    return  res

def calculateMode(data: list[int]) -> list[int]:
    data.sort()
    frequencies: dict[int, int] = {}

    for number in data:
        if number not in frequencies:
            frequencies[number] = 1
        else:
            frequencies[number] += 1

    maxFrequency: int = 0
    modes: list[int] = []
    for number, frequency in frequencies.items():
        if maxFrequency < frequency:
            maxFrequency = frequency
    for number, frequency in frequencies.items():
        if frequency == maxFrequency:
            modes.append(number)

    return modes

def calculateMinimum(data: list[int]) -> int:
    minimum: int = data[0]
    for number in data:
        if number < minimum:
            minimum = number
    return minimum

def calculateMaximum(data: list[int]) -> int:
    maximum: int = data[0]
    for number in data:
        if number > maximum:
            maximum = number
    return maximum

def calculateRange(data: list[int]) -> int:
    data.sort()
    return data[-1] - data[0]

def calculateQuartiles(data: list[int]) -> dict[float, float]:
    data.sort()

    n: int = len(data)
    searchedQuartiles: list[float] = [.1, .25, .5, .75]
    quartiles: dict[float, float] = {}

    for q in searchedQuartiles:
        rank = q * n

        if rank.is_integer():
            lower = int(rank) - 1
            upper = lower + 1
            if upper >= n:
                quartiles[q] = data[lower]
            else:
                quartiles[q] = (data[lower] + data[upper]) / 2
        else:
            quartiles[q] = data[math.ceil(rank) - 1]
    return quartiles

def main():
    data = parseData()

    print(f"Input data: {data}")

    print(f"AVG = {calculateAverage(data)}")
    print(f"VARIANCE = {calculateVariance(data)}")
    print(f"STANDARD DEVIATION = {calculateStandardDeviation(data)}")

    data.sort()
    print(f"Sorted data: {data}")

    print(f"MEDIAN = {calculateMedian(data)}")
    print(f"MODE = {calculateMode(data)}")
    print(f"MINIMUM = {calculateMinimum(data)}")
    print(f"MAXIMUM = {calculateMaximum(data)}")
    print(f"RANGE = {calculateRange(data)}")
    print(f"QUARTILES = {calculateQuartiles(data)}")

if __name__ == '__main__':
    main()
