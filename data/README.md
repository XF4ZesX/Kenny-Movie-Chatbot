# Data folder

The movie dataset is **not stored in this repository** because the files are large
(~44 MB) and freely available to download.

## How to get the data

1. Download the **TMDB 5000 Movie Dataset** from Kaggle:
   https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

2. Place these two files directly into this `data/` folder:
   - `tmdb_5000_movies.csv`
   - `tmdb_5000_credits.csv`

That's it — the app will read the CSV files from here.

> Note: The `.csv` files are intentionally ignored by git (see `.gitignore`),
> so they will never be uploaded to GitHub.
