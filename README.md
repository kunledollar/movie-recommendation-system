# 🎬 Movie Recommendation System

A clean, working starter project for building a movie recommendation system using MovieLens-style CSV files.

## Folder structure

```
movie-recommendation-system/
├── data/
│   ├── raw/           # put movies.csv, ratings.csv (and optionally tags.csv)
│   └── processed/     # saved intermediate outputs
├── notebooks/         # step-by-step notebooks
├── src/               # reusable python modules
├── requirements.txt
├── README.md
└── .gitignore
```

## Quickstart (Windows)

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

## Notebooks

- `01_data_exploration.ipynb`: Load + inspect data, quick plots
- `02_data_cleaning.ipynb`: Clean ratings, drop timestamp, sparsity filtering, build matrix
- `03_recommendation_model.ipynb`: Train Item-KNN, get similar movies + user recommendations

## Data

Expected files in `data/raw/`:

- `movies.csv` with columns: `movieId,title,genres`
- `ratings.csv` with columns: `userId,movieId,rating,timestamp` (timestamp optional)

If you have `tags.csv` it can live in `data/raw/` too (optional).

## License

Use for learning/academic work.
