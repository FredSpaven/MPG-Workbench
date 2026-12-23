# MPG Workbench

Quasi-dimensional (0D, crank-angle) engine model for comparing changes to
valve timing, carburation and gearing on motorcycle fuel consumption.
Current focus: Moto Guzzi V35 II on stock carbs.

- `bsfcmodel/` model code (numba kernels, engine, carbs, vehicle, drive cycle)
- `engines/` engine and bike definitions (YAML; assumptions marked)
- `data/` drive-cycle speed traces (WMTC 3-2, WLTC 3b, ECE-15, UDDS) and their sources
- `routes/` put your own GPX ride logs here; each is run with road grade (kept off GitHub)
- `studies/` scripts for the change studies
- `run_workbench.py` command-line runner; GitHub Actions builds it as a Windows .exe
  (Actions tab, latest run, artifact `mpg-workbench-windows`).

Relative comparisons are more trustworthy than absolute MPG.

Drive-cycle MPG is for a trip from a cold start: oil temperature follows the IR
readings in the engine file, with warm-up, choke and a flat transient allowance.
Gearbox and bevel losses are a load share plus a drag that rises with speed and
cold oil (`driveline` block in the bike file; sources in `studies/driveline_drag_basis.py`).
Steady-cruise MPG is fully warmed up. Mixture is an assumption until measured.

## Running on Windows from source

1. Python 3.12 or newer is needed (3.13 recommended). An older Python can stay
   installed alongside; `run.bat` uses the `py` launcher to pick 3.13, 3.12 or 3.14.
   To add 3.13: download it from python.org, tick "Use admin privileges when
   installing py.exe", and leave "Add python.exe to PATH" unticked.
2. In GitHub Desktop: Fetch origin, then Pull.
3. Double-click `run.bat` in the repository folder. The first run builds a private
   environment in `.venv` (a few minutes, kept out of Git) and shows progress in a
   command window. After that the command window closes at once and the results open
   in their own window. Packages are reinstalled automatically when `requirements.txt` changes.
4. CSV files go to `out/`. Errors are shown in the results window and saved to
   `out/last_error.txt`. `run.bat --console` runs in the command window instead.

The GitHub Actions build of `mpg-workbench.exe` remains as a fallback
(Actions tab, latest run, artifact `mpg-workbench-windows`).
