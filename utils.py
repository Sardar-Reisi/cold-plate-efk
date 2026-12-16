"""
utils.py -- visualization and evaluation.

All fields passed to these functions are dimensionless full fields (from model.full_field),
indexed [j, i]. They are converted to degrees Celsius for plotting with T0 [K] and T_s [K].
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter


# ------------------------------------------------------------------------------------------
# Conversions and metrics
# ------------------------------------------------------------------------------------------

def to_celsius(T_dl, T0, T_s):
    """Dimensionless temperature -> degrees Celsius."""
    return T0 + T_s * np.asarray(T_dl) - 273.15


def rmse(T_a, T_b):
    return np.sqrt(np.mean((np.asarray(T_a) - np.asarray(T_b)) ** 2))


def load_frames(path):
    """Load all saved frames from `path`, sorted by step. Returns a list of dicts."""
    files = sorted(glob.glob(os.path.join(path, "frame_*.npz")))
    return [dict(np.load(f)) for f in files]


# ------------------------------------------------------------------------------------------
# Grid
# ------------------------------------------------------------------------------------------

def plot_grid(g, i_sensors=None, stride=1, save=None):
    """Plot the grid nodes coloured by type, and the sensor locations (dimensionless axes)."""
    x, y, N_x, N_y = g["x"], g["y"], g["N_x"], g["N_y"]
    I, J = np.meshgrid(np.arange(N_x + 1), np.arange(N_y + 1))
    X, Y = np.meshgrid(x, y)
    keep = ((I % stride == 0) | (I == N_x)) & ((J % stride == 0) | (J == N_y))

    types = [
        ("Interior",               (I > 0) & (I < N_x) & (J > 0) & (J < N_y), dict(c="0.6", marker=".", s=10)),
        ("Inlet (T = 0, known)",   (I == 0),                                  dict(c="tab:blue", marker="s", s=20)),
        ("Outlet (dT/dx = 0)",     (I == N_x) & (J > 0) & (J < N_y),          dict(c="tab:green", marker="^", s=20)),
        ("Bottom wall (heat flux)", (J == 0) & (I > 0),                       dict(c="tab:red", marker="o", s=20)),
        ("Top wall (adiabatic)",   (J == N_y) & (I > 0),                      dict(c="tab:purple", marker="o", s=20)),
    ]

    fig, ax = plt.subplots(figsize=(6, 6.5), constrained_layout=True)
    for name, mask, style in types:
        m = mask & keep
        ax.scatter(X[m], Y[m], label=name, zorder=2, **style)
    if i_sensors is not None:
        ax.scatter(x[i_sensors], np.zeros(len(i_sensors)), s=150, facecolors="none",
                   edgecolors="k", linewidths=1.5, label="Sensors", zorder=3)
    ax.set_xlabel(r"$\tilde{x}$")
    ax.set_ylabel(r"$\tilde{y}$")
    ax.set_aspect("equal")
    ax.set_title(f"Grid: {N_x + 1} x {N_y + 1} nodes")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8, frameon=False)
    if save:
        fig.savefig(save, dpi=150)
    return fig


# ------------------------------------------------------------------------------------------
# Fields and gif
# ------------------------------------------------------------------------------------------

def plot_field(ax, field, g, L, H, title="", vmin=None, vmax=None, cmap="coolwarm"):
    """Draw one field (already in the units you want) on an axis; x and y in mm."""
    extent = [0, L * 1e3, 0, H * 1e3]
    im = ax.imshow(field, origin="lower", extent=extent, aspect="auto",
                   cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.set_ylabel("y [mm]")
    return im


def make_comparison_gif(path, g, L, H, T0, T_s, gif_name="comparison.gif", max_frames=100, fps=10):
    """
    Gif with five panels per frame:
        truth | open loop | EKF | |open loop - truth| | |EKF - truth|
    Frames must contain T_true, T_open and T_ekf (dimensionless full fields).
    Temperature panels share one colour scale; error panels share another.
    """
    frames = load_frames(path)
    step = max(1, len(frames) // max_frames)
    frames = frames[::step] + ([frames[-1]] if (len(frames) - 1) % step else [])

    # Common colour scales over all frames
    T_all = np.array([[to_celsius(f[k], T0, T_s) for k in ("T_true", "T_open", "T_ekf")] for f in frames])
    vmin, vmax = T_all.min(), T_all.max()
    err_max = max(np.abs(T_s * (f["T_open"] - f["T_true"])).max() for f in frames)
    err_max = max(err_max, 1e-12)

    fig, axes = plt.subplots(5, 1, figsize=(9, 10), constrained_layout=True, sharex=True)

    def panels(f):
        return [to_celsius(f["T_true"], T0, T_s),
                to_celsius(f["T_open"], T0, T_s),
                to_celsius(f["T_ekf"], T0, T_s),
                np.abs(T_s * (f["T_open"] - f["T_true"])),
                np.abs(T_s * (f["T_ekf"] - f["T_true"]))]

    titles = ["True temperature", "Open loop (nominal diffusivity)", "EKF estimate",
              "|Open loop - true|", "|EKF - true|"]
    ims = []
    for k, (ax, field) in enumerate(zip(axes, panels(frames[0]))):
        if k < 3:
            ims.append(plot_field(ax, field, g, L, H, titles[k], vmin, vmax, "coolwarm"))
        else:
            ims.append(plot_field(ax, field, g, L, H, titles[k], 0, err_max, "viridis"))
    fig.colorbar(ims[0], ax=axes[:3], label="T [°C]")
    fig.colorbar(ims[3], ax=axes[3:], label="Error [K]")
    axes[-1].set_xlabel("x [mm]")
    suptitle = fig.suptitle("")

    writer = PillowWriter(fps=fps)
    with writer.saving(fig, gif_name, dpi=90):
        for f in frames:
            for im, field in zip(ims, panels(f)):
                im.set_data(field)
            suptitle.set_text(f"t = {float(f['t']):.3f} s")
            writer.grab_frame()
    plt.close(fig)
    print(f"Saved {gif_name} ({len(frames)} frames)")


def plot_comparison_frame(frame, g, L, H, T0, T_s, save=None):
    """
    Static version of one gif frame (for the report), five panels:
        truth | open loop | EKF | |open loop - truth| | |EKF - truth|

    frame : a frame dict (from load_frames) or the path to a frame_*.npz file.
    Temperature panels share one colour scale; error panels share another.
    """
    if isinstance(frame, str):
        frame = dict(np.load(frame))

    temps = [to_celsius(frame[k], T0, T_s) for k in ("T_true", "T_open", "T_ekf")]
    errors = [np.abs(T_s * (frame["T_open"] - frame["T_true"])),
              np.abs(T_s * (frame["T_ekf"] - frame["T_true"]))]
    vmin = min(T.min() for T in temps)
    vmax = max(T.max() for T in temps)
    err_max = max(max(e.max() for e in errors), 1e-12)

    titles = ["True temperature", "Open loop (nominal diffusivity)", "EKF estimate",
              "|Open loop - true|", "|EKF - true|"]

    fig, axes = plt.subplots(5, 1, figsize=(9, 10), constrained_layout=True, sharex=True)
    ims = []
    for k, ax in enumerate(axes):
        if k < 3:
            ims.append(plot_field(ax, temps[k], g, L, H, titles[k], vmin, vmax, "coolwarm"))
        else:
            ims.append(plot_field(ax, errors[k - 3], g, L, H, titles[k], 0, err_max, "viridis"))
    fig.colorbar(ims[0], ax=axes[:3], label="T [°C]")
    fig.colorbar(ims[3], ax=axes[3:], label="Error [K]")
    axes[-1].set_xlabel("x [mm]")
    fig.suptitle(f"t = {float(frame['t']):.3f} s")
    if save:
        fig.savefig(save, dpi=150)
    return fig


# ------------------------------------------------------------------------------------------
# Result plots
# ------------------------------------------------------------------------------------------

def plot_parameter(t, theta_hat, sigma_theta, theta_true, theta_nom, save=None):
    """Estimated theta / theta_nom with a +/- 2 sigma band and the true value."""
    t = np.asarray(t)
    r = np.asarray(theta_hat) / theta_nom
    s = np.asarray(sigma_theta) / theta_nom

    fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    ax.fill_between(t, r - 2 * s, r + 2 * s, color="tab:blue", alpha=0.2, label=r"$\pm 2\sigma$")
    ax.plot(t, r, color="tab:blue", label="EKF estimate")
    ax.axhline(theta_true / theta_nom, color="k", ls="--", label="True value")
    ax.axhline(1.0, color="0.5", ls=":", label="Nominal value")
    ax.set_xlabel("t [s]")
    ax.set_ylabel(r"$\hat{\alpha} / \alpha_{\mathrm{nom}}$")
    ax.grid(alpha=0.3)
    ax.legend()
    if save:
        fig.savefig(save, dpi=150)
    return fig


def plot_rmse(t, rmse_open, rmse_ekf, save=None):
    """RMSE of the temperature field over time [K], open loop vs EKF."""
    fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    ax.plot(t, rmse_open, label="Open loop")
    ax.plot(t, rmse_ekf, label="EKF")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("RMSE of temperature field [K]")
    ax.grid(alpha=0.3)
    ax.legend()
    if save:
        fig.savefig(save, dpi=150)
    return fig


def plot_wall(g, L, T0, T_s, T_true, T_open, T_ekf, i_sensors=None, y_meas=None, sigma_meas=None,
              title="", save=None):
    """
    Bottom-wall (processor side) temperature along x: truth, open loop, EKF, and the sensor readings.
    T_* are dimensionless full fields; y_meas are dimensionless measurements; sigma_meas in K.
    """
    x_mm = g["x"] * L * 1e3
    fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
    ax.plot(x_mm, to_celsius(T_true[0, :], T0, T_s), "k-", label="True")
    ax.plot(x_mm, to_celsius(T_open[0, :], T0, T_s), "--", label="Open loop")
    ax.plot(x_mm, to_celsius(T_ekf[0, :], T0, T_s), "-", alpha=0.8, label="EKF")
    if i_sensors is not None and y_meas is not None:
        ax.errorbar(x_mm[i_sensors], to_celsius(y_meas, T0, T_s),
                    yerr=None if sigma_meas is None else 2 * sigma_meas,
                    fmt="o", color="tab:red", capsize=3, label=r"Sensors ($\pm 2\sigma$)")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("Bottom-wall temperature [°C]")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    if save:
        fig.savefig(save, dpi=150)
    return fig


def plot_innovations(t, innovations, S_diag, T_s, save=None):
    """
    Innovations (measurement - predicted measurement) for each sensor with +/- 2 sqrt(S) bands, in K.
    innovations, S_diag : arrays of shape (n_steps, m), dimensionless.
    """
    innovations = T_s * np.asarray(innovations)
    band = 2 * T_s * np.sqrt(np.asarray(S_diag))
    m = innovations.shape[1]

    fig, axes = plt.subplots(m, 1, figsize=(6, 1.8 * m + 0.8), sharex=True,
                             constrained_layout=True, squeeze=False)
    for r in range(m):
        ax = axes[r, 0]
        ax.fill_between(t, -band[:, r], band[:, r], color="0.85", label=r"$\pm 2\sqrt{S}$")
        ax.plot(t, innovations[:, r], ".", ms=3, color="tab:blue", label="Innovation")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel(f"Sensor {r + 1} [K]")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    axes[-1, 0].set_xlabel("t [s]")
    if save:
        fig.savefig(save, dpi=150)
    return fig