import json

import pandas
import matplotlib.pyplot as plt

from typing import Final
from pandas import DataFrame, Series
from main import calculateMinimum, calculateAverage, calculateMedian

DATA_PATH: Final[str] = "./data/tmdb_5000_movies.csv"

def createNumericHistograms(data: DataFrame) -> None:
    numericColumns: list[str] = ["budget", "popularity", "revenue", "runtime", "vote_average", "vote_count"]
    for col in numericColumns:
        plt.figure(figsize=(8, 4))
        plt.hist(data[col], bins="auto", density=False, edgecolor="black", alpha=0.7)
        plt.title(f"Histogram of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()

def parseAllObjectsByName(columnName: str, data: DataFrame) -> Series:
    data[f'{columnName}_list'] = data[columnName].dropna().apply(lambda x: [d['name'] for d in json.loads(x)])
    return data[f'{columnName}_list'].explode()

def getCountOfSequenceOccurrencesByName(columnName: str, data: DataFrame) -> Series:
    return parseAllObjectsByName(columnName, data).value_counts()

def createCategoricalPlots(data: DataFrame) -> None:
    categoricalCols: list[str] = ["genres", "keywords", "original_language", "production_companies", "spoken_languages"]
    complexCols: set[str] = {"genres", "keywords","production_companies", "spoken_languages"}

    for col in categoricalCols:
        if col in complexCols:
            counts = getCountOfSequenceOccurrencesByName(col, data).head(30)
        else:
            series = data[col].dropna().astype(str)
            counts = series.value_counts()

        if counts.empty: continue

        plt.figure(figsize=(10, 5))
        plt.bar(counts.index, counts.values, edgecolor="black")
        plt.xticks(rotation=45, ha="right")
        plt.title(f"Value counts of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()

def calculateRatings(data: DataFrame, useMedian: bool = False) -> dict[str, tuple]:
    ratings  = {}

    sequence = data[data["vote_count"] > 0].dropna()
    m = calculateMinimum(sequence["vote_count"].tolist())

    averageVotes = sequence["vote_average"].tolist()
    c = calculateMedian(averageVotes) if useMedian else calculateAverage(averageVotes)

    for index, row in sequence.iterrows():
        v = row["vote_count"]
        r = row["vote_average"]
        if v + m == 0: continue

        ratings[row["title"]] = (((v / (v + m)) * r) + ((m / (v + m)) * c), row["genres"])
    return ratings

def getTopTenByRatings(ratings: dict) -> list[tuple]:
    sortedItems = sorted(ratings.items(), key=lambda item: item[1][0], reverse=True)
    return sortedItems[:10]

def getAllGenresWithTopFiveByRatings(data: DataFrame, ratings: dict) -> dict[str, list]:
    allGenres = parseAllObjectsByName("genres", data).dropna().unique()
    topGenres: dict[str, list] = {}

    for genre in allGenres:
        count = 0
        for title, (rating, genres) in sorted(ratings.items(), key=lambda item: item[1][0], reverse=True):
            if count >= 5: break
            if genre in genres:
                topGenres.setdefault(genre, []).append((title, rating))
                count += 1
    return topGenres

def printGenresDictionary(d: dict, limit: int = 40):
    for i, (genreName, movies) in enumerate(list(d.items())[:limit], start=1):
        print(f"{i:02}. {genreName} — Movies: {movies}")

def printRatingsDictionary(d: dict, limit: int = 40):
    for i, (title, (rating, _)) in enumerate(list(d.items())[:limit], start=1):
        print(f"{i:02}. {title} — {rating}")

def main():
    data: DataFrame = pandas.read_csv(DATA_PATH)
    createNumericHistograms(data)
    createCategoricalPlots(data)

    ratings: dict = calculateRatings(data)
    printRatingsDictionary(ratings)
    print(f"Top 10: {getTopTenByRatings(ratings)}")
    print("Top 5 for each genre:")
    printGenresDictionary(getAllGenresWithTopFiveByRatings(data, ratings))

    print("\nLet's change C to median\n")

    ratings = calculateRatings(data, True)
    printRatingsDictionary(ratings)
    print(f"Top 10: {getTopTenByRatings(ratings)}")
    print("Top 5 for each genre:")
    printGenresDictionary(getAllGenresWithTopFiveByRatings(data, ratings))

if __name__ == "__main__":
    main()