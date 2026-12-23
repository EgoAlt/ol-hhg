"""
Figures for the classical three-step model of HHG.

Imports the computation from OL_HHG.py (same folder) and writes five figures
to OL_HHG_figures/, as PDF (vector, for the report) and PNG (for slides).

  fig1_return_energy        Ek/Up against birth time and against return time
  fig2_trajectories         x(t)/x0 for four birth phases, up to the return
  fig3_cutoff_intensity     cutoff photon energy against intensity, 800 nm
  fig4_cutoff_wavelength    Ek_max and cutoff harmonic order against wavelength
  fig5_cutoffs              cutoff photon energy against intensity and wavelength,
                            drawn at the text width of the report

Case: argon (Ip = 15.78 eV, Saleh Example 23.5-4), 800 nm, 2e14 W/cm^2, the
case of the report. The check against Saleh in OL_HHG.py stays at 5e14 W/cm^2.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # write files only, no window
import matplotlib.pyplot as plt
import numpy as np

from OL_HHG import (EV, make_laser, birth_phase_scan, return_of,
                    analytic_position, intensity_sweep, wavelength_sweep)

IP_ARGON_EV = 15.78
WAVELENGTH_M = 800e-9
INTENSITY_W_CM2 = 2e14
OUT_DIR = Path(__file__).resolve().parent / "OL_HHG_figures"

# Series colors in a fixed order; line styles and markers also carry identity.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
STYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

SINGLE = 3.4                              # single-column width, inches
DOUBLE = 7.0                              # two-column width, inches
REPORT = 5.25                             # text width of the report, inches


def set_style():
    """One look for every figure: small serif text, light grid, no top or right spine."""
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    })


def save(fig, name):
    """Write the figure as PDF and PNG, then close it."""
    OUT_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}.pdf and {name}.png")


def panel_label(ax, text):
    """Put (a), (b) in the top-left corner of a panel."""
    ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top", ha="left")


# ---------------------------------------------------------------------------
# Figure 1: return energy against birth time and against return time
# ---------------------------------------------------------------------------

def fig1_return_energy(laser):
    birth_deg, return_phase, energy = birth_phase_scan(laser)
    ek = energy / laser.Up                        # Ek in units of Up
    t_birth = birth_deg / 360.0                   # t_i / T
    t_return = return_phase / (2 * np.pi)         # t_r / T
    k = int(np.nanargmax(ek))                     # index of the cutoff

    long_ = np.arange(ek.size) <= k               # born before the peak: long trajectories
    short = np.arange(ek.size) >= k               # born after the peak: short trajectories

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(DOUBLE, 2.6), sharey=True)
    for ax, x in ((ax_a, t_birth), (ax_b, t_return)):
        ax.plot(x[long_], ek[long_], color=ORANGE, ls="--", label="Long trajectories")
        ax.plot(x[short], ek[short], color=BLUE, ls="-", label="Short trajectories")
        ax.plot(x[k], ek[k], "o", color=INK, zorder=3)
        ax.axhline(ek[k], color=INK_2, lw=0.8, ls=":")

    ax_a.text(t_birth[k] + 0.012, ek[k] + 0.12,
              f"$E_k = {ek[k]:.2f}\\,U_p$ at $t_i = {t_birth[k]:.3f}\\,T$", fontsize=8)
    ax_b.text(t_return[k] - 0.02, ek[k] + 0.12, f"$t_r = {t_return[k]:.3f}\\,T$",
              fontsize=8, ha="right")

    ax_a.set_xlabel("Birth time $t_i/T$")
    ax_a.set_ylabel("Return kinetic energy $E_k/U_p$")
    ax_a.set_xlim(0, 0.25)
    ax_b.set_xlabel("Return time $t_r/T$")
    ax_b.set_xlim(0.25, 1.0)
    ax_a.set_ylim(0, 3.8)
    ax_a.legend(loc="center right")
    panel_label(ax_a, "(a)")
    panel_label(ax_b, "(b)")
    fig.tight_layout()
    save(fig, "fig1_return_energy")
    return birth_deg[k]


# ---------------------------------------------------------------------------
# Figure 2: electron trajectories up to the return
# ---------------------------------------------------------------------------

def fig2_trajectories(laser, peak_birth_deg):
    births = [0.0, 5.0, round(peak_birth_deg, 1), 45.0]   # all return; 90 deg would not
    colors = [BLUE, ORANGE, AQUA, YELLOW]

    fig, ax = plt.subplots(figsize=(SINGLE, 2.6))
    for phi_deg, color, ls, marker in zip(births, colors, STYLES, MARKERS):
        phi_i = np.radians(phi_deg)
        phi_r, _ = return_of(phi_i, laser)
        if phi_deg == 0.0:
            phi_r = 2 * np.pi                     # touches x = 0 at T without crossing
        returns = not np.isnan(phi_r)
        phi_end = phi_r if returns else phi_i + 2 * np.pi * 0.6
        phase = np.linspace(phi_i, phi_end, 600)
        x = analytic_position(phase, phi_i, laser) / laser.x0
        label = f"$t_i = {phi_deg / 360:.3f}\\,T$" + ("" if returns else " (no return)")
        ax.plot(phase / (2 * np.pi), x, color=color, ls=ls, label=label)
        if returns:
            ax.plot(phi_end / (2 * np.pi), 0.0, marker, color=color,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=3,
                    clip_on=False)                # keep the return markers whole on the axis

    # The x axis is the line x = 0, so the axes meet only at the origin.
    ax.set_xlabel("Time $t/T$")
    ax.set_ylabel("Position $x/x_0$")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
    fig.tight_layout()
    save(fig, "fig2_trajectories")


# ---------------------------------------------------------------------------
# Figure 3: cutoff photon energy against intensity
# ---------------------------------------------------------------------------

def fig3_cutoff_intensity():
    sweep = intensity_sweep(IP_ARGON_EV, wavelength_m=WAVELENGTH_M)
    intensity = sweep["intensity_w_cm2"] / 1e14

    up_per_unit = sweep["Up_eV"][0] / intensity[0]            # Up (eV) per 1e14 W/cm^2
    i_line = np.linspace(0, intensity.max() * 1.05, 200)
    fit_line = IP_ARGON_EV + sweep["fit_slope"] * up_per_unit * i_line + sweep["fit_intercept_eV"]
    i_gamma = (IP_ARGON_EV / 2) / up_per_unit                 # gamma = 1 where Up = Ip / 2

    fig, ax = plt.subplots(figsize=(SINGLE, 2.6))
    ax.axvspan(0, i_gamma, color=GRID, zorder=0)
    ax.text(i_gamma / 2, 0.93, "$\\gamma > 1$", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, color=INK_2)
    ax.plot(i_line, fit_line, color=BLUE, ls="-",
            label=f"$I_p + {sweep['fit_slope']:.3f}\\,U_p$ (fit)")
    ax.plot(intensity, sweep["cutoff_eV"], "o", color=ORANGE,
            markeredgecolor="white", markeredgewidth=0.8, label="Simulation", zorder=3)

    ax.set_xlabel("Intensity $I$ ($10^{14}$ W/cm$^2$)")
    ax.set_ylabel("Cutoff photon energy (eV)")
    ax.set_xlim(0, i_line.max())
    ax.set_ylim(0, None)
    ax.legend(loc="upper left", bbox_to_anchor=(0.2, 1.0))
    fig.tight_layout()
    save(fig, "fig3_cutoff_intensity")
    return sweep


# ---------------------------------------------------------------------------
# Figure 4: cutoff against wavelength
# ---------------------------------------------------------------------------

def fig4_cutoff_wavelength():
    sweep = wavelength_sweep(IP_ARGON_EV, intensity_w_cm2=INTENSITY_W_CM2)
    lam_um = sweep["wavelength_m"] * 1e6
    ek = sweep["Ek_max_eV"]
    lam_line = np.linspace(lam_um.min() * 0.95, lam_um.max() * 1.05, 200)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(DOUBLE, 2.6))

    ax_a.loglog(lam_line, ek[0] * (lam_line / lam_um[0])**2, color=BLUE, ls="-",
                label="$\\propto\\lambda^2$")
    ax_a.loglog(lam_um, ek, "o", color=ORANGE, markeredgecolor="white",
                markeredgewidth=0.8, label=f"Simulation (slope {sweep['loglog_slope']:.3f})",
                zorder=3)
    ax_a.set_xlabel("Wavelength $\\lambda$ (µm)")
    ax_a.set_ylabel("Maximum return energy $E_{k,\\max}$ (eV)")
    ax_a.minorticks_off()
    ax_a.set_xticks([0.8, 1.0, 1.5, 2.0])
    ax_a.set_xticklabels(["0.8", "1.0", "1.5", "2.0"])
    ax_a.set_yticks([40, 60, 100, 150, 250])
    ax_a.set_yticklabels(["40", "60", "100", "150", "250"])
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.08, 1.0))

    ax_b.plot(lam_um, sweep["cutoff_order"], "s-", color=BLUE, markeredgecolor="white",
              markeredgewidth=0.8)
    ax_b.set_xlabel("Wavelength $\\lambda$ (µm)")
    ax_b.set_ylabel("Cutoff harmonic order $N$")
    ax_b.set_ylim(0, None)

    panel_label(ax_a, "(a)")
    panel_label(ax_b, "(b)")
    fig.tight_layout()
    save(fig, "fig4_cutoff_wavelength")
    return sweep


# ---------------------------------------------------------------------------
# Figure 5: both cutoff laws in one row, for the report
# ---------------------------------------------------------------------------

def fig5_cutoffs(by_intensity, by_wavelength):
    intensity = by_intensity["intensity_w_cm2"] / 1e14
    lam_um = by_wavelength["wavelength_m"] * 1e6
    up_i = by_intensity["Up_eV"][0] / intensity[0]            # Up (eV) per 1e14 W/cm^2
    up_l = by_wavelength["Up_eV"][0] / lam_um[0]**2           # Up (eV) per um^2
    slope = by_intensity["fit_slope"]                         # Ek_max / Up from the fit
    case_i = INTENSITY_W_CM2 / 1e14
    case_cutoff = IP_ARGON_EV + slope * up_i * case_i

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(REPORT, 2.3))

    i_line = np.linspace(0, 10.5, 200)
    i_gamma = (IP_ARGON_EV / 2) / up_i                        # gamma = 1 where Up = Ip / 2
    ax_a.axvspan(0, i_gamma, color=GRID, zorder=0)
    ax_a.text(i_gamma / 2, 0.97, "$\\gamma > 1$", transform=ax_a.get_xaxis_transform(),
              ha="center", va="top", fontsize=6.5, color=INK_2)
    ax_a.plot(i_line, IP_ARGON_EV + slope * up_i * i_line, color=BLUE,
              label=f"$I_p + {slope:.2f}\\,U_p$")
    ax_a.plot(intensity, by_intensity["cutoff_eV"], "o", color=ORANGE,
              markeredgecolor="white", markeredgewidth=0.6, label="Simulation", zorder=3)
    ax_a.set_xlabel("Intensity ($10^{14}$ W cm$^{-2}$)")
    ax_a.set_xlim(0, 10.5)
    ax_a.set_xticks([0, 2, 4, 6, 8, 10])

    lam_line = np.linspace(0.75, 2.05, 200)
    ax_b.plot(lam_line, IP_ARGON_EV + slope * up_l * lam_line**2, color=BLUE,
              label=f"$I_p + {slope:.2f}\\,U_p$")
    ax_b.plot(lam_um, by_wavelength["cutoff_eV"], "o", color=ORANGE,
              markeredgecolor="white", markeredgewidth=0.6, label="Simulation", zorder=3)
    ax_b.set_xlabel("Wavelength (µm)")
    ax_b.set_xlim(0.7, 2.1)

    # The case of the report: 800 nm, 2e14 W/cm^2.
    for ax, x in ((ax_a, case_i), (ax_b, WAVELENGTH_M * 1e6)):
        ax.plot(x, case_cutoff, "s", ms=9, mfc="none", mec=INK, mew=1, zorder=4)
        ax.set_ylim(0, 260)
        ax.set_ylabel("Cutoff photon energy (eV)")
        ax.legend(loc="lower right")
    # Each title gives the quantity that the panel keeps fixed.
    ax_a.set_title(f"(a) {WAVELENGTH_M * 1e9:.0f} nm", loc="left")
    ax_b.set_title(f"(b) ${case_i:.0f}\\cdot10^{{14}}$ W cm$^{{-2}}$", loc="left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig5_cutoffs")


if __name__ == "__main__":
    set_style()
    laser = make_laser(INTENSITY_W_CM2, WAVELENGTH_M)
    print(f"Argon, {WAVELENGTH_M * 1e9:.0f} nm, {INTENSITY_W_CM2:.0e} W/cm^2, "
          f"Up = {laser.Up / EV:.2f} eV")
    peak = fig1_return_energy(laser)
    fig2_trajectories(laser, peak)
    by_intensity = fig3_cutoff_intensity()
    by_wavelength = fig4_cutoff_wavelength()
    fig5_cutoffs(by_intensity, by_wavelength)
    print("Cutoff (eV) against intensity:", by_intensity["cutoff_eV"].round(1))
    print("Cutoff (eV) against wavelength:", by_wavelength["cutoff_eV"].round(1))
    print("Cutoff order against wavelength:", by_wavelength["cutoff_order"].round(1))
    print(f"Peak birth phase {peak:.1f} deg; intensity fit slope {by_intensity['fit_slope']:.4f}; "
          f"wavelength log-log slope {by_wavelength['loglog_slope']:.4f}")
    print(f"Keldysh gamma, wavelength sweep: {by_wavelength['keldysh'].round(2)}")
    print(f"Figures in {OUT_DIR}")
