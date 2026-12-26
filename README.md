# Sensor data validation: which errors do the checks miss?

A pipeline that validates and cleans synthetic sensor readings, plus a small experiment that measures how many planted errors different checks find.

This is an independent learning project. The data is generated, and nothing here has been deployed in production.

## The problem

A cleaned dataset can pass every rule and still contain wrong values. With real data you often can't tell how many, because you don't know the truth. With generated data you do, so each check can be scored.

## Part 1: cleaning pipeline

**Data.** One million readings (record ID, sensor ID, timestamp, value, status) from 499 sensors, one per second. Values follow a normal distribution with mean 50 and standard deviation 10.

**Planted problems.** 2% of values are removed, 1% of rows have their sign flipped (some were already missing), 5,000 rows are copied, and about 1% of statuses get extra spaces and lower case.

**Method.** Status text is tidied. Then each row is checked in this order, and rejected rows are saved to `quarantine.csv` with the first rule they broke:

1. Exact duplicate
2. Same record ID with different contents
3. Sensor ID outside 1 to 499
4. Missing timestamp
5. Status other than OK, WARN or FAIL
6. Missing value
7. Value of 0 or less

Negative values are rejected, not flipped back, because with real data you wouldn't know the sign was the only fault.

**Result.**

| Rows | Count |
|---|---|
| Raw | 1,005,000 |
| Exact duplicates | 5,000 |
| Missing values | 20,000 |
| Values of 0 or less | 9,817 |
| Clean | 970,183 |

Rules 2 to 5 reject nothing here. The tests feed them bad rows to show they work.

## Part 2: detection experiment

**Setup.** 200,000 readings from 500 sensors. Each sensor has its own mean (20 to 80) and noise (1 to 5). About 1% of rows get each of three errors: sign flip, value times ten, and a spike of *k* times the sensor's noise.

**Detectors.**

- Fixed rule: value of 0 or less.
- Global robust z-score: the fixed rule, plus distance from the median of all data, scaled by the median absolute deviation (MAD), above 3.5.
- Per-sensor robust z-score: the same, using each sensor's own median and MAD.

**Results** (*k* = 5, mean of five seeds):

| Measure | Fixed rule | Global | Per sensor |
|---|---|---|---|
| Precision | 1.000 | 1.000 | 0.987 |
| Recall, all errors | 0.334 | 0.670 | 0.971 |
| Recall, sign flips | 1.000 | 1.000 | 1.000 |
| Recall, times ten | 0.000 | 0.999 | 1.000 |
| Recall, spikes | 0.006 | 0.006 | 0.912 |

![Spike recall](results/spike_recall.png)

**Against theory.** If each sensor's true mean and noise were known and the noise is normal, the chance of catching a spike is Φ(k − 3.5) + Φ(−k − 3.5).

| Spike size *k* | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|
| Theory | 0.309 | 0.692 | 0.933 | 0.994 | 1.000 |
| Per sensor, measured | 0.268 | 0.645 | 0.912 | 0.990 | 1.000 |

The measured values are a little lower. The detector has to estimate each median and MAD from about 400 readings, some of them wrong. Lowering the error rate from 1% to 0.1% per type raised recall at *k* = 5 only from 0.912 to 0.919, so contamination explains a small part of the gap. I haven't isolated the rest.

## Performance

One CPU core, Linux, Python 3.12.3. Single run per size, so expect some variation.

| Rows | 100,000 | 1,000,000 | 3,000,000 |
|---|---|---|---|
| Generate (s) | 0.03 | 0.21 | 0.69 |
| Clean (s) | 0.04 | 0.53 | 2.10 |
| Write CSV (s) | 0.15 | 1.57 | 4.55 |
| Write Parquet (s) | 0.04 | 0.13 | 0.34 |
| CSV size (MB) | 5.0 | 50.6 | 154.0 |
| Parquet size (MB) | 2.5 | 19.7 | 59.0 |
| Peak process memory (MB) | 188 | 360 | 806 |

Writing CSV is the slowest step. Parquet would be a better output for large files. Everything is held in memory on one machine, so much larger data would need chunked or out-of-core processing, which is not implemented.

## Limitations

- I chose both the errors and the detectors, so the scores only apply to these error types.
- Noise is normal and independent over time. Real sensors drift and have correlated readings.
- The 3.5 threshold is a common convention and was not tuned.
- A sensor that is wrong most of the time would distort its own median.

## Next questions

- How does recall change when a sensor drifts slowly instead of spiking?
- Can a model of the sensor's behaviour over time find errors that a z-score misses?

## Run it

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.run_pipeline
python -m scripts.run_experiment
pytest
python -m scripts.benchmark      # optional
jupyter notebook notebooks/pipeline.ipynb
```

## Layout

```
src/         data_generation, validation, cleaning, experiment
scripts/     run_pipeline, run_experiment, benchmark
tests/       test_pipeline.py
notebooks/   pipeline.ipynb
results/     tables and figure produced by the scripts
```

Built with Python, NumPy, pandas, Matplotlib, pytest and Jupyter.
