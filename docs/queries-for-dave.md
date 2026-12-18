# Queries for Dave

Open items the model needs from you. Ticked items are answered.

## From the workshop manual (Fri 18 Dec)
- [ ] Peak torque: value and rpm
- [ ] Peak power rpm (and the figure, to compare with the model's 33 hp @ 8,100)
- [ ] Mk2 gearbox ratios, input pair and bevel ratio
- [ ] Carb type stamped on the bodies: VHB 26 or PHBH 28
- [ ] Stock jetting: pilot jet, main jet, needle type and clip notch, needle jet, slide (cutaway) number, air screw turns
- [ ] Does the manual quote a fuel consumption figure? If so, the conditions (constant speed, test cycle or road test)
- [x] Idle speed: just under 1,900 rpm (using 1,875)

## On the bike
- [ ] Oil grade (model uses 20W-50 as a placeholder)
- [~] IR readings, first set (Dave, 18 Dec): after an 18-mile rural commute ending with ~1 mile at 30-40 mph,
      ambient 9 C, dry: cylinders LH 99 C / RH 92 C, sump 58 C. Cylinder readings on the head near the plug,
      bare but grubby matt alloy; sump on black oily muck (both matt, so IR readings credible; alloy may read a few C low).
- [ ] IR readings after a steady run of 15 minutes or more: head (near the plug) and sump.
      Two runs: about 30 mph and about 50-60 mph. Note ambient temperature, gear and speedo reading.
- [ ] Tyre sizes fitted, front and rear
- [ ] Rough weight with you aboard, and any fairing or luggage
- [ ] GPS recording of a ride, with elevation (GPX). Drop it in the routes/ folder; it stays off GitHub
- [ ] Flywheel and clutch assembly: weight and outside diameter, if known or easy to find (model assumes 0.03 kg m2 at the crank, +-50%)
- [x] Ignition advance: centrifugal only (Dave). Still needed: the advance curve from the manual (degrees vs rpm)
- [x] Screen/luggage: no screen; top box fitted, little MPG effect at low speeds (Dave). CdA kept at 0.50
- [ ] Rolling-resistance data for the tyres, if you can find it (model assumes Crr 0.018; textbook values are vague)
- [ ] Measured intake length: valve to carb, carb to bellmouth (estimates 120 + 100 mm in use)

## Later
- [ ] Measured MPG for the stock setup, after the blind-estimate report

## Open modelling question: WOT power shortfall
With Sandoval-Heywood friction the model gives 29.2 hp at 8,100 rpm against 32-35 hp claimed.
Two explanations, not yet separable:
1. Missing intake/exhaust tuning (ram). Dave feels a noticeable torque gain around the tuned speeds;
   the model has no wave dynamics, so peaks near tuned rpm are missing.
2. S-H friction too high at high rpm (fitted on 3-7 litre car engines; piston-skirt term grows with speed).
Friday's torque figure and rpm should separate them: a torque peak well above the model's at mid rpm
points to (1); a shortfall growing steadily with rpm points to (2). Part-load MPG is little affected by (1).
