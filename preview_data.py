"""
Phase 2 — Quick data preview.
Loads the TMDB movies CSV and prints basic info so we can confirm
the file is healthy before building the recommender.
Run with:  ./venv/bin/python preview_data.py
"""

import pandas as pd

# Load the CSV into a pandas DataFrame (think: a spreadsheet in memory).
df = pd.read_csv("data/tmdb_5000_movies.csv")

# 1. Shape = (number of rows, number of columns)
print("Shape (rows, columns):", df.shape)

# 2. All column names available in the dataset
print("\nColumn names:")
print(list(df.columns))

# 3. The columns we actually care about for recommendations
print("\nFirst 5 movies (title + genres):")
print(df[["title", "genres"]].head())

# 4. Show what a raw 'genres' value looks like (it's a JSON-style string!)
print("\nWhat one raw 'genres' cell looks like:")
print(df["genres"].iloc[0])
