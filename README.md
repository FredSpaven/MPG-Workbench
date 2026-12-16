# MPG Workbench

Quasi-dimensional (0D, crank-angle) engine model for comparing changes to
valve timing, carburation and gearing on motorcycle fuel consumption.
Current focus: Moto Guzzi V35 II on stock carbs.

- `bsfcmodel/` model code (numba kernels, engine, carbs, vehicle, drive cycle)
- `engines/` engine and bike definitions (YAML; assumptions marked)
- `data/` WMTC class 3-2 speed trace and its source
- `studies/` scripts for the change studies
- `run_workbench.py` command-line runner; GitHub Actions builds it as a Windows .exe
  (Actions tab, latest run, artifact `mpg-workbench-windows`).

Relative comparisons are more trustworthy than absolute MPG.
