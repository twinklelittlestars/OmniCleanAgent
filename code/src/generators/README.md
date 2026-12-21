# Rebuild the experiment inputs

Use these steps to rerun rule discovery and the five proposal generators with the saved rule plans. Run all commands from the repository root after installing the [main dependencies](../../../README.md).

## Requirements

- Linux, Git, CPython 3.9 and 3.12 with development headers and venv, a JDK, R, PostgreSQL and its development tools.
- C/C++ compilers, SuiteSparse, BLAS and LAPACK. The R packages require Rcpp, RcppEigen and Matrix.
- Add `Rscript`, `javac`, `java` and `pg_config` to PATH. The PostgreSQL binary directory must include `initdb` and `pg_ctl`. Run as a regular user so HoloClean can start its temporary database.

## Installation

```bash
python -m pip install -r code/src/rules/discovery/requirements.txt
python code/src/rules/discovery/assets.py
python code/src/generators/authors.py
python code/src/generators/authors.py --check
bash code/src/generators/install.sh
export R_LIBS_USER="$PWD/.envs/r"
Rscript code/src/generators/r_packages.R
```

Set `R_LIBS_USER` again in a new shell. The installer accepts `PYTHON39` and `PYTHON312` for custom interpreter paths. Source revisions and package versions are pinned in [src/generators](./).

## Run

```bash
python code/main.py --dataset all --mode rebuild --out output/rebuild
```

Use `--keep-work` to retain intermediate results and logs. The default worker timeout is 600 seconds per invocation. Set `OMNICLEAN_TOOL_TIMEOUT` to adjust it.
