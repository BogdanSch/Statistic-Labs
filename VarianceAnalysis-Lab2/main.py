from typing import Final

def calculateGeneralSumSquaresVariance(data: list[list[int]], overallMean: float) -> float:
    sGeneral: float = 0
    for group in data:
        for value in group:
            sGeneral += (value - overallMean) ** 2
    return sGeneral

def calculateFactorSumSquaresVariance(groupMeans: list[float], overallMean: float, qGroup: int) -> float:
    sFactor: float = 0
    for groupMean in groupMeans:
        sFactor += (groupMean - overallMean) ** 2
    return qGroup * sFactor

def main():
    criticalFisherValue: Final[float] = 3.10
    data: list[list[int]] = [
        [140, 141, 140,	141, 142, 145],
        [150, 149, 150, 147, 141, 143],
        [147, 147, 145, 150, 150, 146],
        [144, 147, 142, 146, 148, 150]
    ]

    print("Significance level (α): 0.05\n")

    groupMeans: list[float] = [sum(group) / len(group) for group in data]
    allValues: list[int] = [value for group in data for value in group]
    overallMean: float = sum(allValues) / len(allValues)
    
    print("Group Means and Overall Mean:")
    print(f"\tGroup Means: {groupMeans}")
    print(f"\tOverall Mean: {round(overallMean, 2)}")

    p: int = len(data)
    qGroup: int = len(data[0])
    qTotal: int = p * qGroup

    dfFactor = p - 1
    dfError = qTotal - p
    dfTotal = qTotal - 1
    print("\nDegrees of Freedom:")
    print(f"\tFactor: {dfFactor}\n\tError: {dfError}\n\tTotal: {dfTotal}\n")

    print("Sum of Squares Variance:")
    sGeneral = calculateGeneralSumSquaresVariance(data, overallMean)
    sFactor = calculateFactorSumSquaresVariance(groupMeans, overallMean, qGroup)
    sError = sGeneral - sFactor
    print(f"\tGeneral Sum of Squares Variance: {round(sGeneral, 4)}")
    print(f"\tFactor Sum of Squares Variance: {round(sFactor, 4)}")
    print(f"\tError Sum of Squares Variance: {round(sError, 4)}\n")

    factorVariance = sFactor / dfFactor
    errorVariance = sError / dfError
    print(f"Factor Variance: {round(factorVariance, 4)}")
    print(f"Error Variance: {round(errorVariance, 4)}")

    fisherCriterion = factorVariance / errorVariance
    print(f"\nFisher's Criterion: {round(fisherCriterion, 4)}")
    print(f"Critical Fisher Value: {criticalFisherValue}\n")

    if fisherCriterion > criticalFisherValue:
        print("Reject the null hypothesis: Significant differences exist between group means.")
    else:
        print("Fail to reject the null hypothesis: No significant differences between group means.")

if __name__ == "__main__":
    main()