from typing import Final
from distributions import Uniform, NormalBoxMuller, Exponential

NUMBER_OF_DATA: Final[int] = 100000

def main():
    a: int = 10
    b: int = 20
    u = Uniform("Uniform", a, b)
    print(f"Рівномірно розподілена величина в [10, 20]: {u.transform():.4f}")
    u.generateData(NUMBER_OF_DATA)
    u.visualisePdf()
    u.visualiseCdf()

    e = Exponential("Exponential")
    print(f"Експоненційно розподілена величина: {e.transform():.4f}")
    e.generateData(NUMBER_OF_DATA)
    e.visualisePdf()
    e.visualiseCdf()

    nbm = NormalBoxMuller("Normal Box Muller")

    values = nbm.transform()
    print(f"Нормально розподілена величина (y1): {values[0]:.4f}")
    print(f"Нормально розподілена величина (y2): {values[1]:.4f}")

    nbm.generateData(NUMBER_OF_DATA)
    nbm.visualisePdf()
    nbm.visualiseCdf()

if __name__ == "__main__":
    main()