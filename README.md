# OmniCleanAgent

This repository contains the code and data for **OmniCleanAgent: A Self-Orchestrating Cleaning Agent for Relational Data**.

## Datasets

We use four datasets from the [Raha benchmark](https://github.com/BigDaMa/raha/tree/master/datasets).

| Dataset | Rows | Attributes | Test rows |
| --- | ---: | ---: | ---: |
| Hospital | 1,000 | 19 | 755 |
| Rayyan | 1,000 | 11 | 800 |
| Beers | 2,410 | 10 | 1,928 |
| Flights | 2,376 | 6 | 1,891 |

Each dataset includes the dirty table, 20 labeled development rows, a held-out test set and `inputs.zip`. The archive contains the schema, data split, rule plan and intermediate tool outputs.

## Reproduce the results

We use Qwen (`qwen3.8-flash`) for rule selection. The default run reuses the saved plans and tool outputs, then runs OmniCleanAgent on the dirty tables offline.

Run from the repository root with Python 3.12.

```bash
python -m pip install -r code/requirements.txt
python code/main.py --dataset all
python code/check.py output
```

For a single dataset, pass the same option (e.g., `--dataset hospital`) to both scripts. For repeat runs, use `--out` and pass the new directory to `check.py`.

Predictions and scores are saved under `output/<dataset>/`. The evaluator uses `normalized.csv` to compute precision, recall and F1.

[Optional tool setup](code/TOOL_SETUP.md)
