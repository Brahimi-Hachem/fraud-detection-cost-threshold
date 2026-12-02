param([Parameter(Position=0)][ValidateSet("setup","download","lint","test","run","notebook")][string]$Task = "test")
switch ($Task) {
  "setup"    { py -3.12 -m venv .venv; .\.venv\Scripts\python -m pip install -e ".[dev]" }
  "download" { .\.venv\Scripts\python data\download_data.py }
  "lint"     { .\.venv\Scripts\ruff check . }
  "test"     { .\.venv\Scripts\ruff check .; .\.venv\Scripts\python -m pytest }
  "run"      { .\.venv\Scripts\python -m fraud_cost.pipeline }
  "notebook" { .\.venv\Scripts\python -m nbconvert --to notebook --execute --inplace notebooks\01_eda.ipynb }
}
