import math
import pandas
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms

from matplotlib.patches import Ellipse
from pandas import Series
from typing import Final

DATA_PATH: Final[str] = "./BP_BMI_Dataset.csv"
SCALE_COEFFICIENT: Final[float] = 2.15
SET_RANGE: Final[int] = 2000

def drawEllipse(bmis: Series, systolicPressures: Series, ax, **kwargs):
    bmiMean = bmis.mean()
    systolicPressureMean = systolicPressures.mean()

    r = calculateCorrelationCoefficient(bmis, systolicPressures)

    xRadius = math.sqrt(1 + r)
    yRadius = math.sqrt(1 - r)

    ellipse = Ellipse((0, 0), width=xRadius * SCALE_COEFFICIENT, height=yRadius * SCALE_COEFFICIENT, linestyle='--', **kwargs)

    stdX = calculateStandardDeviation(bmis, bmiMean)
    stdY = calculateStandardDeviation(systolicPressures, systolicPressureMean)

    maxDistX = max(abs(bmis - bmiMean) / stdX)
    maxDistY = max(abs(systolicPressures - systolicPressureMean) / stdY)
    scaleFactor = max(maxDistX, maxDistY)

    xScale = stdX * scaleFactor
    yScale = stdY * scaleFactor

    transform = transforms.Affine2D().rotate_deg(45).scale(xScale, yScale).translate(bmiMean, systolicPressureMean)
    ellipse.set_transform(transform + ax.transData)
    return ax.add_patch(ellipse)

def visualize(bmis: Series, systolicPressures: Series) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(bmis, systolicPressures, alpha=0.7)
    drawEllipse(bmis, systolicPressures, ax, edgecolor='red', facecolor='none',
                 linewidth=2, label='Density Ellipse')
    ax.set_title(f"Correlation between BMI and Systolic Pressures")
    ax.set_xlabel(f"BMI")
    ax.set_ylabel("Systolic pressure")
    ax.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def calculateCovariance(bmis: Series, systolicPressures: Series, bmiMean: float, systolicMean: float) -> float:
    bmiAndSystolicPressureProduct: Series = bmis * systolicPressures
    bmiAndSystolicPressureProductMean: float = bmiAndSystolicPressureProduct.mean()
    return (bmiAndSystolicPressureProductMean - bmiMean * systolicMean)

def calculateStandardDeviation(sequence: Series, mean: float) -> float:
    result: float = 0
    for i in range(len(sequence)):
        result += (sequence.iloc[i] - mean) ** 2
    return math.sqrt((result / (len(sequence) - 1)))

def calculateCorrelationCoefficient(bmis: Series, systolicPressures: Series) -> float:
    bmiMean = bmis.mean()
    systolicMean = systolicPressures.mean()

    covariance = calculateCovariance(bmis, systolicPressures, bmiMean, systolicMean)

    stdBmi = calculateStandardDeviation(bmis, bmiMean)
    stdSystolic = calculateStandardDeviation(systolicPressures, systolicMean)

    return covariance / (stdBmi * stdSystolic)

def main():
    data = pandas.read_csv(DATA_PATH).iloc[0:SET_RANGE].dropna(subset=["BMI", "BP_Sy"])
    bmis = data["BMI"]
    systolicPressures = data["BP_Sy"]

    visualize(bmis, systolicPressures)

    print(f"\nSTATISTICAL RESULTS (n={SET_RANGE}, α = 0,05):\n")
    r = calculateCorrelationCoefficient(bmis, systolicPressures)
    print(f"r = {r:.4f}")

    absR = abs(r)
    if absR == 0:
        strength = "None"
    elif absR < 0.3:
        strength = "Weak"
    elif absR < 0.5:
        strength = "Moderate"
    elif absR < 0.7:
        strength = "Noticeable"
    elif absR < 0.9:
        strength = "Strong"
    else:
        strength = "Very Strong"

    direction = "Positive" if r > 0 else "Negative"
    print(f"Relationship Strength: {strength}")
    print(f"Relationship Direction: {direction}")

    df = SET_RANGE - 2
    print(f"df = {df}\n")

    criticalStudentCoefficient: float = 1.645
    studentCoefficient: float = (r * math.sqrt(df)) / math.sqrt(1 - r ** 2)

    print(f"t_practical = {studentCoefficient}")
    print(f"t_critical = {criticalStudentCoefficient}\n")

    if abs(studentCoefficient) > criticalStudentCoefficient:
        print("t_practical > t_critical, reject the null hypothesis!")
        print("Linear correlation coefficient is significant")
    else:
        print("t_practical < t_critical, accept the null hypothesis!")
        print("Linear correlation coefficient is not statistically significant")

if __name__ == '__main__':
    main()