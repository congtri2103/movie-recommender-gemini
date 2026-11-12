# Baseline evaluation

Install Python 3.10 or newer and pandas. Download and extract MovieLens 100K locally as described in `docs/EXTERNAL_RESOURCES.md` in the repository root. Do not commit the dataset.

Run the evaluation from the repository root, substituting the directory containing `u1.base` and `u.item`:

```bash
python project/src/run_eval.py --data-dir /path/to/ml-100k --output-dir /path/to/results
```

The loader and validation modules are supplied by the data-loader branch (PR #2). Each fold uses its supplied training and test files. Popularity counts ratings in train, removes the target user's train-rated movies, and sorts ties by movie ID. Precision@10 uses a denominator of 10 even when fewer than ten items are returned. Eligible users have a training history and a test rating of at least 4; test-unrated movies are treated as non-relevant, an offline approximation.

Global and user mean baselines are evaluated on rating prediction with RMSE and MAE. The user mean falls back to the global train mean for unseen users. A separate popularity fit time covers creation of the ranking and seen-item lookup. Recommendation latency includes seen lookup, filtering, and returning the top 10, but does not include loading data or metric calculation. For each fold, latency is measured three times for each of the first 50 user IDs present in train across all folds. The reported latency is the median over all these measurements pooled together, on the machine running the experiment. Timings depend on machine and implementation; compare methods using the same measurement setup.

`baseline_per_fold.csv` contains the individual fold results, and `baseline_summary.csv` reports the mean and sample standard deviation for each numeric field. Outputs are generated artifacts, not fixed reference results.
