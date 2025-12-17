import math
import random
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod

class Distribution(ABC):
    data: list[float] = []
    name: str
    def __init__(self, name: str):
        self.name = name
    @abstractmethod
    def transform(self):
        """Transform the uniform distribution on interval [0, 1] according to the specified distribution."""
        pass
    def generateData(self, number: int) -> None:
        """Generates the array of random values"""
        self.data = []
        for i in range(number):
            result = self.transform()

            if isinstance(result, tuple):
                self.data.extend(result)
            else:
                self.data.append(result)
    def visualisePdf(self) -> None:
        """Visualise the transformed distribution according to the specified distribution."""
        plt.figure(figsize=(8, 4))
        plt.hist(self.data, bins="auto", density=True, cumulative=False, edgecolor="black", alpha=0.7)
        plt.title(f"Pdf of {self.name} distribution")
        plt.xlabel(f"{self.name} distribution")
        plt.ylabel("Density")
        plt.tight_layout()
        plt.show()

    def getCdfCoords(self) -> tuple[list[float], list[float]]:
        samplesSorted = sorted(self.data)
        n = len(samplesSorted)
        probabilities = [(i + 1) / n for i in range(n)]
        return  samplesSorted, probabilities
    def visualiseCdf(self) -> None:
        """Visualise the cumulative distribution function according to the specified distribution."""
        samples, probabilities = self.getCdfCoords()
        plt.figure(figsize=(8, 4))
        plt.plot(samples, probabilities, alpha=0.7)
        plt.title(f"Cdf of {self.name} distribution")
        plt.xlabel(f"{self.name} distribution")
        plt.ylabel("Probability")
        plt.tight_layout()
        plt.show()

class Uniform(Distribution):
    def __init__(self, name:str, a: float, b: float):
        super().__init__(name)
        if a >= b: raise ValueError("a must be greater than b")
        self.a = a
        self.b = b
    def transform(self) -> float:
        x = random.random()
        y = self.a + x * (self.b - self.a)
        return y

class Exponential(Distribution):
    def __init__(self, name:str):
        super().__init__(name)
    def transform(self) -> float:
        while True:
            y = -math.log(random.random())
            if y <= 1:
                return y

class NormalBoxMuller(Distribution):
    def __init__(self, name:str):
        super().__init__(name)
    def transform(self) -> tuple[float, float]:
        x1: float = random.random()
        x2: float = random.random()

        r: float = math.sqrt(-2.0 * math.log(x1))
        theta: float = 2.0 * math.pi * x2

        y1: float = r * math.cos(theta)
        y2: float = r * math.sin(theta)
        return y1, y2