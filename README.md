# Movie Night for Two
COMP 3106A - Fall 2026

A two-person movie recommendation system using user-based k-nearest neighbours (k-NN).

The system compares three recommendation methods:

- **Raw:** Average predicted star ratings.
- **Percentile:** Average personal rating percentiles.
- **Adaptive:** A weighted combination that gives percentiles more influence as viewer's average ratings diverge.

## Requirements

- Python 3.10+
- NumPy (automatically installed)

## Running the Project

Run the following commands from the project directory. On macOS or Linux, replace `python` with `python3`.

| Command | Description |
|---------|-------------|
| `python run.py` | Run the default interactive demonstration. |
| `python run.py download` | Download and verify the dataset. |
| `python run.py demo --users <id1> <id2> --interactive` | Compare recommendations for two eligible viewers and reveal their actual ratings. |
| `python run.py recommend <id1> <id2> --top <n>` | Recommend the top n movies for two viewers. |
| `python run.py evaluate` | Evaluate all three recommendation methods. |
| `python run.py --help` | Display available commands. |

## Dataset

The first run creates a virtual environment, installs NumPy and downloads MovieLens 100K.

If the download fails:

1. Download [ml-100k.zip](https://files.grouplens.org/datasets/movielens/ml-100k.zip).
2. Create a `data/` directory in the project folder.
3. Place `ml-100k.zip` inside without extracting it.
4. Run the program again.

## Evaluation

The default evaluation covers 11,431 test pairs. Results are saved to `results/metrics.json` and can be compared with `reference_results.json`.

## Reference

Harper, F. M., & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems, 5(4).