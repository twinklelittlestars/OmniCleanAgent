# Proposal generators

The five external components of OmniCleanAgent run independently on the original dirty table. The Python workers use separate environments. Their dependencies and author revisions are pinned in [src/generators](src/generators).

## Installation

Use Linux with Git, a JDK, R, PostgreSQL server and development tools, C/C++ compilers, SuiteSparse, BLAS, LAPACK, and CPython 3.9 and 3.12 with venv and development headers. On Debian or Ubuntu the system packages include `default-jdk r-base-dev postgresql libpq-dev build-essential libsuitesparse-dev libblas-dev liblapack-dev`. The R packages need Rcpp, RcppEigen and Matrix. Run the commands below from the project root using a writable R library. The main Python environment is described in the README.

```bash
python3.12 code/src/generators/authors.py
python3.12 code/src/generators/authors.py --check
bash code/src/generators/install.sh
export R_LIBS_USER="$PWD/.envs/r"
Rscript code/src/generators/r_packages.R
```

Set `R_LIBS_USER` to this same absolute directory in subsequent shells. The first command downloads four Git checkouts under `vendor/`. Raha and Baran use the `raha==1.26` Python distribution. The second command checks the source revisions without network access. The workers use only the local installation during training. To use preinstalled environments, set these variables to absolute paths.

| Variable | Default relative to the project root |
| --- | --- |
| OMNICLEAN_VENDOR | vendor/ containing missForest, BClean, holoclean and Horizon |
| OMNICLEAN_RAHA | .envs/raha/bin/python |
| OMNICLEAN_BCLEAN | .envs/bclean/bin/python |
| OMNICLEAN_HOLOCLEAN | .envs/holoclean/bin/python |
| R_LIBS_USER | R's user library |

The worker timeout is 600 seconds per invocation. On a slower machine, set `OMNICLEAN_TOOL_TIMEOUT` to a larger number of seconds before starting a new run.

Use `PYTHON39` and `PYTHON312` to select the interpreters when running the installation script. Put `Rscript`, `javac`, `java` and `pg_config` on PATH. The PostgreSQL installation selected by `pg_config --bindir` must contain `initdb` and `pg_ctl`. Run as a regular user. The HoloClean worker starts a temporary PostgreSQL instance on loopback and stops it on exit.

## Inputs and settings

- missForest uses ranger, 100 trees, at most 10 iterations, one thread and unordered factor handling set to `ignore`.
- BClean uses the BIC configuration of the candidate generator with one worker and one pass. The worker disables the author's evaluation bookkeeping in a temporary source copy.
- HoloClean receives shared suspects and compatible denial constraints. Its original feature set includes the initial-value feature.
- Raha and Baran use the same 20 development rows as the main method. The adapter checks the source files before training.
- Horizon uses algorithm 0 with ordinary functional dependencies discovered on the dirty table. It abstains when none apply. The adapter compiles a temporary copy with the reference comparator removed.

Each worker writes its own logs in the working directory. The generator stops on execution failure. Use `--keep-work` to retain component outputs and proposal records.
