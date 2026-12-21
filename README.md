# OmniCleanAgent

This repository contains the source code and data for the paper:

**"OmniCleanAgent: A Self-Orchestrating Cleaning Agent for Relational Data."**

## File Structure

```
OmniCleanAgent/
├── code/
│   ├── main.py              # Main entry point
│   ├── src/                 # Cleaning procedures, dual graphs, and priority queue
│   └── requirements.txt     # Python dependencies
├── data/
│   ├── hospital/
│   ├── rayyan/
│   ├── beers/
│   └── flights/
└── README.md
```

## Datasets

The experiments use four datasets from the [Raha benchmark](https://github.com/BigDaMa/raha/tree/master/datasets).

| Dataset | Rows | Attributes | Test rows |
| --- | ---: | ---: | ---: |
| Hospital | 1,000 | 19 | 755 |
| Rayyan | 1,000 | 11 | 800 |
| Beers | 2,410 | 10 | 1,928 |
| Flights | 2,376 | 6 | 1,891 |

Each folder contains the dirty table, schema, split, 20 labeled development rows, and held-out reference rows. `plan.json` records the LLM-selected rules using the nine family IDs in the paper. `inputs.json.xz` contains the rule discovery results and the proposals from external tools for the original input.

## Requirements

```
Python 3.12
numpy==1.26.4
pandas==2.2.3
rapidfuzz==3.14.7
jsonschema==4.26.0
```

## How to Run

From the repository root, run:

```bash
cd code
python -m pip install -r requirements.txt
python main.py --dataset hospital
```

OmniCleanAgent runs offline. It validates the plan, filters rules, detects violations, generates local proposals, and schedules and reviews cleaning operations. The evaluator reads `test.csv` after the predictions are saved.

## Parameters

- `--dataset` (required): `hospital`, `rayyan`, `beers`, `flights`, or `all`.
- `--out`: Output directory. The default is `output/` under the repository root. Use a new directory for each run.
- `--keep-work`: Save the intermediate tables, graphs, and event logs.

## Examples

### Run OmniCleanAgent on Flights

```bash
python main.py --dataset flights --out ../output/flights_run
```

### Run all four datasets

```bash
python main.py --dataset all --out ../output/main
```

Each dataset produces `native.csv`, `normalized.csv`, `status.json`, `seal.json`, and `metrics.json`. The main experiment scores `normalized.csv` after applying the shared representation mapping learned from the development rows. The elapsed time in `metrics.json` measures the local run with the supplied inputs.
