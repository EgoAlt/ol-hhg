
"""
Classical three-step model of high-harmonic generation (HHG).

Physics and benchmarks: Saleh and Teich, Fundamentals of Photonics, 3rd ed.,
section 23.5D (eqs. 23.5-37 to 23.5-39, Example 23.5-4).

One electron is born at rest at x = 0 at time t_i in the field E(t) = E0 cos(w0 t).
Equation of motion is solved numerically, the first return to x = 0 is found, 
and the return energy gives the photon energy Ip + Ek.
"""

from dataclasses import dataclass

import numpy as np
from scipy import constants as sc
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

# CONSTANTS--------------------------------------
E_CHARGE = sc.e                         # C
M_E = sc.m_e                            # kg
C = sc.c                                # m/s
HBAR = sc.hbar                          # J s
ETA0 = np.sqrt(sc.mu_0 / sc.epsilon_0)  # impedance of free space, ohm
EV = sc.e                               # J per eV, same value as e, for conversion
#------------------------------------------------


@dataclass
class Laser:
    intensity_w_cm2: float
    wavelength_m: float
    E0: float       # peak field, V/m
    omega0: float   # angular frequency, rad/s
    T: float        # period, s
    Up: float       # ponderomotive energy, J
    v0: float       # velocity scale e E0 / (m w0), m/s
    x0: float       # length scale 2 e E0 / (m w0^2), m


# Laser parameters from the intensity (W/cm^2) and wavelength (m).
def make_laser(intensity_w_cm2, wavelength_m):
    intensity = intensity_w_cm2 * 1e4   # W/cm^2 -> W/m^2
    E0 = np.sqrt(2 * ETA0 * intensity)  # from I = E0^2 / (2 eta0)
    omega0 = 2 * np.pi * C / wavelength_m
    T = 2 * np.pi / omega0
    Up = E_CHARGE**2 * E0**2 / (4 * M_E * omega0**2)
    v0 = E_CHARGE * E0 / (M_E * omega0)
    x0 = 2 * E_CHARGE * E0 / (M_E * omega0**2)

    # Self-check from Saleh: m v0^2 = 4 Up
    assert np.isclose(M_E * v0**2, 4 * Up, rtol = 1e-12)

    return Laser(intensity_w_cm2, wavelength_m, E0, omega0, T, Up, v0, x0)


def analytic_velocity(phase, birth_phase, laser):
    return laser.v0 * (np.sin(phase) - np.sin(birth_phase))


def analytic_position(phase, birth_phase, laser):
    return 0.5 * laser.x0 * (np.cos(birth_phase) - np.cos(phase) - (phase - birth_phase) 
                             * np.sin(birth_phase))

     
def analytic_return_energy(return_phase, birth_phase, laser):
    return 2 * laser.Up * (np.sin(return_phase) - np.sin(birth_phase))**2


def newton_rhs(phase, state, laser):
    """
    Newton's equation of motion with the phase phi = w0 t as the time variable.

    m x'' = e E0 cos(w0 t), Saleh's sign convention, becomes dx/dphi = v / w0 and
    dv/dphi = v0 cos(phi).

    In seconds, time is of order 1e-15.
    SciPy locates events to an absolute tolerance of 9e-16 (a third of a laser period).
    Using phase units instead, that tolerance is negligible.
    """
    x, v = state
    return [v / laser.omega0, laser.v0 * np.cos(phase)]


def trajectory(birth_phase, laser, n_cycles=2.0, dense=False):
    """
    Integrate from birth (x = 0, v = 0) until the electron returns.

    The independent variable is the phase. Returns the solve_ivp result.

    sol.t_events[0] is empty if the electron does not come back within n_cycles periods.
    """
    # Event: x = 0 after birth.
    def back_at_ion(phase, state, laser):
        return state[0]
    
    # The electron first moves along cos(birth_phase). 
    # A return crosses x = 0 the other way, and this also skips the root at birth.
    # The 1e-12 margin treats cos(90 deg), which rounds to 6e-17, as zero.
    back_at_ion.terminal = True
    back_at_ion.direction = -1.0 if np.cos(birth_phase) > 1e-12 else 1.0
    
    return solve_ivp(newton_rhs, (birth_phase, birth_phase + 2 * np.pi * n_cycles),
                     [0.0, 0.0], args=(laser,), method="DOP853", rtol=1e-10, 
                     atol=[1e-12 * laser.x0, 1e-12 * laser.v0], max_step=2 * np.pi /200, 
                     events=back_at_ion, dense_output=dense,)


# Return phase (rad) and kinetic energy (J), or (nan, nan) if no return.
def return_of(birth_phase, laser):
    sol = trajectory(birth_phase, laser)
    if sol.t_events[0].size == 0:
        return np.nan, np.nan
    phase_return = sol.t_events[0][0]
    v_return = sol.y_events[0][0][1]
    return phase_return, 0.5 * M_E * v_return**2


def birth_phase_scan(laser, step_deg=0.1):
    """
    Scan the birth phase over the first quarter cycle.

    0 deg and 90 deg are left out: the 0 deg electron touches x = 0 at
    t = T without crossing it (zero energy), and the 90 deg one never returns.

    Both are checked analytically in check_benchmarks().
    """
    birth_deg = np.arange(step_deg, 90.0, step_deg)
    return_phase = np.empty_like(birth_deg)
    energy = np.empty_like(birth_deg)
    for k, phi_deg in enumerate(birth_deg):
        return_phase[k], energy[k] = return_of(np.radians(phi_deg), laser)
    return birth_deg, return_phase, energy


# x(t) on a time grid for each birth phase, run past the return.
# Uses the analytic formula, already checked against the solver in step 3.
def trajectories(laser, birth_deg_list=(0.0, 17.0, 45.0, 90.0), 
                 n_cycles=1.2, n_points=1000):
    curves = {}
    for phi_deg in birth_deg_list:
        phi_i = np.radians(phi_deg)
        phase = np.linspace(phi_i, phi_i + 2 * np.pi * n_cycles, n_points)
        curves[phi_deg] = (phase / laser.omega0, analytic_position(phase, phi_i, laser))
    return curves


# Peak Ek: a 1 deg scan, then a bounded refinement around the best point.
def max_return_energy(laser):
    coarse_deg = np.arange(1.0, 90.0, 1.0)
    coarse_energy = [return_of(np.radians(d), laser)[1] for d in coarse_deg]
    best = coarse_deg[int(np.nanargmax(coarse_energy))]

    result = minimize_scalar(lambda d: -return_of(np.radians(d), laser)[1],
                             bounds=(best - 1.0, best + 1.0), method="bounded",
                             options={"xatol": 1e-6},)
    return -result.fun, result.x    # energy (J), birth phase (deg)


def keldysh(Ip_eV, Up_eV):
    return np.sqrt(Ip_eV / (2 * Up_eV))


def intensity_sweep(Ip_eV, wavelength_m=800e-9, 
                    intensities_w_cm2=np.linspace(1e14, 1e15, 10)):
    Up_eV, Ek_max_eV = [], []
    for I in intensities_w_cm2:
        laser = make_laser(I, wavelength_m)
        Up_eV.append(laser.Up / EV)
        Ek_max_eV.append(max_return_energy(laser)[0] / EV)
    Up_eV, Ek_max_eV = np.array(Up_eV), np.array(Ek_max_eV)

    slope, intercept = np.polyfit(Up_eV, Ek_max_eV, 1)  # expect 3.17 and 0
    return {
        "intensity_w_cm2": intensities_w_cm2,
        "Up_eV": Up_eV,
        "Ek_max_eV": Ek_max_eV,
        "cutoff_eV": Ip_eV + Ek_max_eV,
        "fit_slope": slope,
        "fit_intercept_eV": intercept,
        "keldysh": keldysh(Ip_eV, Up_eV),
    }


def wavelength_sweep(Ip_eV, intensity_w_cm2=5e14, 
                     wavelengths_m=np.linspace(0.8e-6, 2.0e-6, 7)):
    Up_eV, Ek_max_eV, photon_eV = [], [], []
    for lam in wavelengths_m:
        laser = make_laser(intensity_w_cm2, lam)
        Up_eV.append(laser.Up / EV)
        Ek_max_eV.append(max_return_energy(laser)[0] / EV)
        photon_eV.append(HBAR * laser.omega0 / EV)
    Up_eV, Ek_max_eV, photon_eV = map(np.array, (Up_eV, Ek_max_eV, photon_eV))

    slope, _ = np.polyfit(np.log(wavelengths_m), np.log(Ek_max_eV), 1) # expect 2
    return {
        "wavelength_m": wavelengths_m,
        "Up_eV": Up_eV,
        "Ek_max_eV": Ek_max_eV,
        "cutoff_eV": Ip_eV + Ek_max_eV,
        "cutoff_order": (Ip_eV + Ek_max_eV) / photon_eV,
        "loglog_slope": slope,
        "keldysh": keldysh(Ip_eV, Up_eV),
    }


def check_benchmarks():
    Ip_argon_eV = 15.78
    laser = make_laser(5e14, 800e-9)
    T = laser.T

    print("Step 1: argon, 800 nm, 5e14 W/cm^2")
    print(f"  E0     = {laser.E0:.4g} V/m      (expect 6.14e10)")
    print(f"  omega0 = {laser.omega0:.4g} rad/s  (expect 2.355e15)")
    print(f"  T      = {T * 1e15:.3f} fs        (expect 2.67)")
    print(f"  Up     = {laser.Up / EV:.2f} eV        (expect 29.9)")
    print(f"  x0     = {laser.x0 * 1e9:.3f} nm        (formula 3.89; Saleh prints 1.94)")

    # Numerical x(t) against the analytic one, for a 30 deg birth
    phi_i = np.radians(30.0)
    sol = trajectory(phi_i, laser, dense=True)
    phase = np.linspace(sol.t[0], sol.t[-1], 2000)
    x_num = sol.sol(phase)[0]
    x_ana = analytic_position(phase, phi_i, laser)
    print("\nStep 3: solver against analytic x(t), 30 deg birth")
    print(f"  max |dx| / x0 = {np.max(np.abs(x_num - x_ana)) / laser.x0:.2e}"
          "   (expect about the tolerance, 1e-10)")
    
    # Birth-phase scan
    birth_deg, return_phase, energy = birth_phase_scan(laser)
    k = int(np.nanargmax(energy))
    v_peak = np.sqrt(2 * energy[k] / M_E)
    analytic = analytic_return_energy(return_phase, np.radians(birth_deg), laser)
    print("\nBirth-phase scan")
    print(f"  Ek_max / Up     = {energy[k] / laser.Up:.4f}   (expect 3.17)")
    print(f"  birth at max    = {birth_deg[k]:.1f} deg = {birth_deg[k] / 360:.3f} T"
          "   (expect about 0.05 T)")
    print(f"  return at max   = {return_phase[k] / (2 * np.pi):.3f} T   (expect about 0.7 T)")
    print(f"  v_return / v0   = {v_peak / laser.v0:.3f}   (expect 1.26)")
    print(f"  solver vs Saleh energy formula: max rel. diff "
          f"{np.nanmax(np.abs(energy - analytic) / laser.Up):.2e} (in units of Up)")
    print(f"  returns found   = {np.sum(~np.isnan(energy))} of {birth_deg.size}")

    # Edge cases, analytic (see birth_phase_scan docstring)
    print("\nEdge cases")
    x_at_T = analytic_position(2 * np.pi, 0.0, laser)
    print(f"  t_i = 0: x(T) = {x_at_T:.1e} m, v(T) = "
          f"{analytic_velocity(2 * np.pi, 0.0, laser):.1e} m/s (returns at T, zero energy)")
    phase = np.linspace(0, 2 * np.pi, 10001)
    print(f"  t_i = 0: farthest excursion = "
          f"{analytic_position(phase, 0.0, laser).max() * 1e9:.3f} nm (expect x0)")
    for phi_deg in (100.0, 135.0, 170.0):
        _, Ek = return_of(np.radians(phi_deg), laser)
        print(f"  born at {phi_deg:.0f} deg (between T/4 and T/2): "
              f"{'no return' if np.isnan(Ek) else 'RETURNS (unexpected)'}")
    
    # Benchmark check: Example 23.5-4
    Ek_max, _ = max_return_energy(laser)
    photon_max_eV = Ip_argon_eV + Ek_max / EV
    hbar_w0_eV = HBAR * laser.omega0 / EV
    M = Ek_max / EV / hbar_w0_eV
    print("\nExample 23.5-4 (argon)")
    print(f"  E_max          = {Ek_max / EV:.1f} eV   (expect 94.8)")
    print(f"  W + E_max      = {photon_max_eV:.1f} eV  (expect 110.6)")
    print(f"  wavelength     = {sc.h * C / (photon_max_eV * EV) * 1e9:.1f} nm  (expect 11.2)")
    print(f"  M              = {M:.1f}        (expect about 61)")
    print(f"  T / M          = {T / M * 1e18:.1f} as   (expect 43.8)")

    # Sweeps and entry point
    by_intensity = intensity_sweep(Ip_argon_eV)
    print("\nStep 7: cutoff against intensity (800 nm)")
    print(f"  fit Ek_max = {by_intensity['fit_slope']:.4f} Up "
          f"+ {by_intensity['fit_intercept_eV']:.1e} eV   (expect 3.17 Up + 0)")
    print(f"  Keldysh gamma: {by_intensity['keldysh'].round(2)}")

    by_wavelength = wavelength_sweep(Ip_argon_eV)
    print("\nStep 8: cutoff against wavelength (5e14 W/cm^2)")
    print(f"  log-log slope of Ek_max = {by_wavelength['loglog_slope']:.4f}   (expect 2)")
    print(f"  cutoff order N: {by_wavelength['cutoff_order'].round(1)}")
    print(f"  Keldysh gamma:  {by_wavelength['keldysh'].round(2)}")


if __name__ == "__main__":
    check_benchmarks()