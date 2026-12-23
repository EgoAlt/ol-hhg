# Classical three-step model of HHG

Code for the classical simulation in §3.2 of "High Harmonic Generation and Attosecond Pulses", a group report for Optics and Lasers at Instituto Superior Técnico (IST), 2026/27. It solves Newton's equation for an electron in a laser field, finds when it comes back to the ion, and turns the return energy into the emitted photon energy. The model and every benchmark number come from Saleh and Teich, *Fundamentals of Photonics*, 3rd ed., §23.5D (eqs. 23.5-37 to 23.5-39 and Example 23.5-4).

## Files

| File | What it does |
|---|---|
| `OL_HHG.py` | The computation: laser parameters, Newton's equation, return detection, the birth-phase scan and the intensity and wavelength sweeps. Run on its own, it prints a benchmark check. |
| `OL_HHG_plots.py` | Imports `OL_HHG.py` and draws the five simulation figures into `OL_HHG_figures/`. |
| `OL_HHG_figures/` | The five figures, each as PDF (vector, for the report) and PNG (for slides). |

## Requirements

Python 3 with NumPy, SciPy and Matplotlib. Tested with Python 3.11.5, NumPy 2.4.6, SciPy 1.17.1 and Matplotlib 3.11.2.

## How to run

Keep the two `.py` files in the same folder, because the plotting script imports the other one. Then run them from that folder:

```bash
python3 OL_HHG.py
python3 OL_HHG_plots.py
```

The first prints each computed value next to the value it should match. The second redraws the figures. Each takes under a minute on an idle laptop, most of it in the intensity and wavelength sweeps.

## The model

One electron leaves the ion at rest at x = 0 at a birth time t_i, in the field E(t) = E0 cos(ω0 t), whose period is T = 2π/ω0. The ion's Coulomb field is ignored. The code follows Saleh's sign, m x'' = +e E(t), and the report uses m z'' = -e E(t), so z = -x. The energies and times are the same. The code integrates Newton's equation with SciPy's `solve_ivp` (DOP853), using the phase φ = ω0 t as the time variable, and stops at the first return to x = 0. The photon energy is Ip + Ek, where Ip is the ionization energy and Ek is the kinetic energy at the return.

Energies are given in units of the ponderomotive energy Up = e^2 E0^2 / (4 m ω0^2), and speeds in units of v0 = e E0 / (m ω0), as in Saleh.

Argon enters only through its ionization energy, Ip = 15.78 eV (the value Saleh uses).

## What the benchmark check tests

For argon at 800 nm and 5 × 10^14 W/cm^2, the code reproduces:

| Quantity | Code | Saleh |
|---|---|---|
| Ponderomotive energy Up | 29.88 eV | 29.9 eV (computed from his formulas) |
| Peak return energy | 3.1731 Up | about 3.17 Up |
| Birth time of the peak | 0.050 T (18.0°) | about 0.05 T |
| Return time of the peak | 0.700 T | about 0.7 T |
| Return speed at the peak | 1.260 v0 | 1.26 v0 |
| Emax | 94.8 eV | 94.8 eV |
| Highest photon energy, Ip + Emax | 110.6 eV (11.2 nm) | 110.6 eV (about 11.2 nm) |
| Births between T/4 and T/2 | no return | never return |

It also checks the numerical trajectory against Saleh's analytic x(t) (they agree to about 1e-15 of x0), and that the peak return energy scales as Up across the intensity sweep and as λ^2 across the wavelength sweep.

Two printed values differ from Saleh, and both differences are expected.

- x0 comes out as 3.894 nm, not 1.94 nm. Example 23.5-4 prints 1.94 nm next to the formula x0 = 2 e E0 / (m ω0^2), but that formula gives 3.89 nm. The printed number equals e E0 / (m ω0^2), half the defined x0. Eq. 23.5-38, Fig. 23.5-15(a) and the text on p. 1144 all make x0 the farthest excursion, which the code finds to be 3.894 nm.
- T/M comes out as 43.6 as, not 43.8 as. Saleh rounds the harmonic count M to 61 before dividing. The code divides by M = 61.2.

## The figures

The five simulation figures are for argon. Their case is the one in the report, 800 nm and 2 × 10^14 W/cm^2, where Up = 11.95 eV, the cutoff is 53.7 eV (order 34.7) and the Keldysh parameter is 0.81. The check against Saleh keeps his 5 × 10^14 W/cm^2.

1. `fig1_return_energy`: return energy Ek/Up against birth time (a) and against return time (b), split into long and short trajectories. The peak gives the cutoff law, Ip + 3.17 Up.
2. `fig2_trajectories`: position x/x0 against time for births at 0°, 5°, 18° and 45° of the cycle, each up to its return.
3. `fig3_cutoff_intensity`: cutoff photon energy against intensity at 800 nm, from 1 to 10 × 10^14 W/cm^2, with the fitted line. The shaded region is where the Keldysh parameter γ = sqrt(Ip / 2Up) is above 1, so the tunneling picture does not hold there.
4. `fig4_cutoff_wavelength`: at 2 × 10^14 W/cm^2, (a) Emax against wavelength from 0.8 to 2.0 µm on log-log axes, with slope 2, and (b) the cutoff harmonic order.
5. `fig5_cutoffs`: the cutoff photon energy against intensity (a) and wavelength (b) in one row, drawn at the text width of the report. The open squares mark the case of the report. The report prints only this one of the five, as Fig. 7.

## Using the functions in your own script

```python
from OL_HHG import make_laser, return_of
import numpy as np

laser = make_laser(5e14, 800e-9)                  # intensity in W/cm^2, wavelength in m
phase_r, energy = return_of(np.radians(18.0), laser)
print(phase_r / (2 * np.pi), energy / laser.Up)   # return time in T, energy in Up
```

Energies come out in joules, so divide by `laser.Up` or by `OL_HHG.EV` to get Up or eV.

## AI use

Claude (Anthropic) wrote the computation code and the plotting code at Lucas Lino's request. Lucas retyped the computation code. The Acknowledgements of the report declare this use.
