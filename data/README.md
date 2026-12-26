wmtc_class3-2.csv: WMTC stage 2 speed trace, class 3-2 (vmax >= 140 km/h), parts 1-3, 1 s steps.
Source: Commission Delegated Regulation (EU) No 134/2014, Annex II Appendix 6, Tables Ap6-7 to Ap6-10
(part 1, classes 2-2 and 3), Ap6-15 to Ap6-18 (part 2, classes 2-2 and 3), Ap6-23 to Ap6-26 (part 3, class 3-2).
Text taken from github.com/legalize-dev/legalize-eu (eu/d0/32014R0134.md) and parsed with parse_wmtc.py.
Distances 4.07 / 9.11 / 15.74 km; maxima 60.0 / 94.9 / 125.3 km/h. Weighting for class 3: 0.25 / 0.50 / 0.25.

wmtc_class2-1.csv: the same test for bikes under 115 km/h (71 mph), or class 1 part 1 for bikes under 150 cc and
100 km/h. Same source, Tables Ap6-3 to Ap6-6 (part 1) and Ap6-11 to Ap6-14 (part 2, reduced speed); weighting 0.30 / 0.70.
Written by: parse_wmtc.py 32014R0134.md wmtc_class2-1.csv 2-1

Comparison cycles (written by make_cycles.py; checked against published distance and maximum speed):
- wltc_class3b.csv: WLTC class 3b (UN GTR 15), from the European Commission JRC `wltp` package 0.1.2a0 on PyPI
  (wltp/cycles/class3.py, class_data_b; checksum 83758.6 matches). Parts low/medium/high/extra-high.
  23.27 km, max 131.3 km/h. Result is whole-cycle (total fuel over total distance).
- ece15x4.csv: ECE-15 urban cycle four times (the urban part of NEDC; the old ECE R40 test), same package
  (wltp/cycles/nedc.py, first 780 s). 4.06 km, max 50 km/h.
- udds.csv: US EPA UDDS (FTP-72, LA-4), from NREL FASTSim (github.com/NREL/fastsim, branch fastsim-2,
  python/fastsim/resources/cycles/udds.csv). 1,370 s, 11.99 km, max 91.3 km/h.
