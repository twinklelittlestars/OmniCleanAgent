# OmniCleanAgent

This repository contains the source code and data for the paper

**"OmniCleanAgent: A Self-Orchestrating Cleaning Agent for Relational Data."**

## File Structure

```text
OmniCleanAgent/
├── code/
│   ├── main.py               # Main entry point
│   ├── requirements.txt      # Python dependencies
│   └── src/
│       ├── agent/            # Worklist, priority queue and graph updates
│       ├── rules/            # Data profiling, rule selection and discovery
│       ├── generators/       # External cleaning tools
│       ├── candidates/       # Repair candidate generation
│       ├── evidence/         # Evidence aggregation and admission
│       ├── validation/       # Candidate and constraint checks
│       ├── feedback/         # Evidence refresh and review
│       └── experiments/      # Data loading, evaluation and verification
├── data/                     # Datasets and experiment inputs
└── README.md
```

## Datasets

We use four datasets from the [Raha benchmark](https://github.com/BigDaMa/raha/tree/master/datasets).

- [Hospital](https://github.com/BigDaMa/raha/tree/master/datasets/hospital)
- [Rayyan](https://github.com/BigDaMa/raha/tree/master/datasets/rayyan)
- [Beers](https://github.com/BigDaMa/raha/tree/master/datasets/beers)
- [Flights](https://github.com/BigDaMa/raha/tree/master/datasets/flights)

Each dataset contains the dirty table (`dirty.csv`), 20 labeled development rows (`dev_labels.csv`), the held-out reference (`test.csv`) and the experiment inputs (`inputs.zip`). The program reads the archive directly.

## Requirements

We recommend Python 3.12 with the following packages.

```text
numpy==1.26.4
pandas==2.2.3
rapidfuzz==3.14.7
jsonschema==4.26.0
```

From the repository root, install the dependencies and stay in `code/` for the commands below.

```bash
cd code
python -m pip install -r requirements.txt
```

## How to Run

```text
python main.py --dataset DATASET [options]
```

We use Qwen (`qwen3.8-flash`) for rule selection. The default run reuses the saved rule plans and intermediate tool outputs. It runs the cleaning agent offline and evaluates the cleaned tables on the held-out rows.

## Parameters

### Required

- `--dataset` selects `hospital`, `rayyan`, `beers`, `flights` or `all`.

### Optional

- `--out PATH` sets the output directory. The default is `output/` at the repository root. For repeat runs, choose a new directory.
- `--keep-work` retains intermediate files and event logs.
- `--no-eval` saves the cleaned tables without scoring them.
- `--check` compares existing predictions, repair counts, action counts and stopping conditions with the paper results. It does not rerun cleaning.
- `--mode` selects `paper` (default), `rebuild` (rerun the tools with saved plans) or `fresh` (request new plans and rerun the tools). The latter two require the [tool setup](code/src/generators/README.md).
- `--allow-profile-upload` is required only with `--mode fresh`. It allows the program to send a data profile and sample values to the configured model.

## Examples

### Run OmniCleanAgent on Hospital

```bash
python main.py --dataset hospital --out ../output/single
```

### Reproduce the results on all four datasets

```bash
python main.py --dataset all
```

### Verify the results

```bash
python main.py --dataset all --check
```

Each dataset has its own output directory. The program saves the original repair output in `native.csv` and the cleaned table after shared representation mapping in `normalized.csv`. The reported precision, recall and F1 in `metrics.json` are computed on `normalized.csv`.
