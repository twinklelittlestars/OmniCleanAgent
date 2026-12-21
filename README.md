# OmniCleanAgent

This repository contains the source code and data for the paper

**OmniCleanAgent: A Self-Orchestrating Cleaning Agent for Relational Data**

## File Structure

```
OmniCleanAgent/
├── code/
│   ├── main.py
│   ├── src/
│   │   ├── planner.py       # LLM rule selection
│   │   ├── discovery/       # Rule discovery and verification
│   │   ├── generators/      # External proposal generators
│   │   └── agent.py         # Worklist, dual graphs, scheduling and review
│   ├── tests/
│   ├── requirements.txt
│   ├── discovery-requirements.txt
│   └── TOOL_SETUP.md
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

Each experiment starts with `dirty.csv`, the schema, an entity split and 20 labeled development rows. Only the evaluator reads `test.csv`, after the predictions are saved and sealed. The main table scores the shared representation learned from the development rows.

## How to Run

Run the following commands from the repository root with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python code/main.py --dataset hospital --mode paper
```

| Mode | Rule selection | Rule mining and external proposals |
| --- | --- | --- |
| `paper` (default) | Saved plan | Saved tool outputs in `inputs.json.xz` |
| `rebuild` | Saved plan | Recomputed from the dirty table |
| `fresh` | New LLM request | Recomputed from the dirty table |

Each mode profiles the table, validates the plan, discovers supplemental FDs, filters rules, detects conflicts, learns transformations, builds local candidates and runs the same agent. The plans in `plan.json` use the nine family IDs in the paper. The saved tool outputs contain intermediate evidence.

### Reproduce the main experiment

```bash
python code/main.py --dataset all --mode paper --out output/paper
python code/check.py output/paper
```

The check compares both prediction files, the repair counts, the number of actions and the stopping condition with the paper run.

### Rebuild the tools locally

Install the [proposal generators](code/TOOL_SETUP.md) and the rule discovery dependencies. The setup commands download the required source code and rule resources. Cleaning in this mode runs offline.

```bash
python -m pip install -r code/discovery-requirements.txt
python code/src/discovery/assets.py
python code/main.py --dataset all --mode rebuild --out output/rebuild
```

### Run from the dirty table with a new LLM plan

Use the same tool installation as for `rebuild`. Copy [.env.example](.env.example) to `.env` in the repository root and set the Bailian endpoint, model and API key. Environment variables take precedence. This mode sends a dirty-table profile including sample values to the configured API. It reads neither `plan.json` nor `inputs.json.xz` from the dataset folder. A new plan can change the results.

```bash
python code/main.py --dataset hospital --mode fresh --allow-profile-upload --out output/fresh
```

## Parameters and Output

- `--dataset` accepts `hospital`, `rayyan`, `beers`, `flights` or `all`.
- `--out` selects the output directory. Use a new location for each run.
- `--keep-work` retains the profile, intermediate files, graphs and event logs.
- `--no-eval` runs cleaning without a test reference.

Each run saves `plan.json`, `run.json`, `native.csv`, `normalized.csv`, `seal.json` and `status.json`. Evaluation adds `metrics.json` with precision, recall, F1 and the elapsed time of the selected mode.
