# Logged routes

Put GPX files from a phone or GPS unit here. Each one is run as a drive cycle,
with road grade from its elevation, every time MPG Workbench runs.

GPX files in this folder are not committed to the repository (see .gitignore),
as they hold location data.

The import smooths GPS noise: positions over 5 fixes, speed over 5 s,
elevation over 400 m. Stops longer than 2 minutes count as engine-off.
