"""
model.py -- forward model of the processor cold-plate channel.

Dimensionless energy equation (x~ = x/L, y~ = y/H, t~ = tU/L, T~ = (T - T0)/Ts):

    dT/dt + u(y) dT/dx = theta * ( eps d2T/dx2 + (1/eps) d2T/dy2 ),    theta = 1/Pe,  u = 6y(1-y)

    inlet   x = 0 : T = 0
    outlet  x = 1 : dT/dx = 0               (ghost point)
    bottom  y = 0 : dT/dy = -Pe/Pe_nom      (ghost point, heat flux from the processor)
    top     y = 1 : dT/dy = 0               (ghost point, adiabatic)

Finite differences (upwind advection, central diffusion) give the MOL system

    dT/dt = A(theta) T + b,      A(theta) = A_adv + theta * A_diff

and implicit Euler gives

    M(theta) T_{n+1} = T_n + dt b,      M(theta) = I - dt A(theta)

Unknowns: nodes i = 1..N_x, j = 0..N_y  (the inlet column i = 0 is known).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# -------- Grid --------
def make_grid(grid):
    """
    grid = (number of nodes in x, number of nodes in y).

    Returns a dict with the dimensionless node coordinates, the velocity at each y-node,
    the number of intervals N_x, N_y, the grid spacings, and the number of unknowns N.
    """
    N_x = grid[0] - 1
    N_y = grid[1] - 1
    dx = 1 / N_x
    dy = 1 / N_y
    x = np.arange(N_x + 1) * dx
    y = np.arange(N_y + 1) * dy
    u = 6 * y * (1 - y)                  # Poiseuille profile, mean = 1
    N = N_x * (N_y + 1)                  # unknowns: i = 1..N_x, j = 0..N_y
    return dict(N_x=N_x, N_y=N_y, dx=dx, dy=dy, x=x, y=y, u=u, N=N)


def idx(i, j, N_x):
    """Map grid node (i, j) to the index of the unknown vector."""
    return j * N_x + (i - 1)


# -------- Assemble A_adv, A_diff and b --------

def _assemble_one(g, a_W, a_E, a_S, a_N, a_P, wall_gradient):
    """
    Assemble a matrix from given stencil coefficients (arrays over j), applying the
    boundary conditions with ghost points. `wall_gradient` is G in dT/dy = -G at y = 0.

    Returns the sparse matrix and the vector of known terms.
    """
    N_x, N_y, dy, N = g["N_x"], g["N_y"], g["dy"], g["N"]
    T_inlet = 0.0

    rows, cols, vals = [], [], []
    b = np.zeros(N)

    def add_node(row, i, j, coeff):
        """Add coeff * T[i, j] to equation `row`: into the matrix, or into b if it is the inlet."""
        if coeff == 0.0:
            return
        if i == 0:
            b[row] += coeff * T_inlet
        else:
            rows.append(row)
            cols.append(idx(i, j, N_x))
            vals.append(coeff)

    for j in range(N_y + 1):
        for i in range(1, N_x + 1):
            row = idx(i, j, N_x)

            # Centre
            add_node(row, i, j, a_P[j])

            # West
            add_node(row, i - 1, j, a_W[j])

            # East  (outlet ghost: T[N_x+1, j] = T[N_x-1, j])
            if i == N_x:
                add_node(row, i - 1, j, a_E[j])
            else:
                add_node(row, i + 1, j, a_E[j])

            # South (bottom ghost: T[i, -1] = T[i, 1] + 2 dy G)
            if j == 0:
                add_node(row, i, j + 1, a_S[j])
                b[row] += a_S[j] * 2 * dy * wall_gradient
            else:
                add_node(row, i, j - 1, a_S[j])

            # North (top ghost: T[i, N_y+1] = T[i, N_y-1])
            if j == N_y:
                add_node(row, i, j - 1, a_N[j])
            else:
                add_node(row, i, j + 1, a_N[j])

    A = sp.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()
    return A, b


def assemble(g, epsilon, Pe_nom):
    """
    Build the matrices of the MOL system  dT/dt = (A_adv + theta * A_diff) T + b.

    A_adv  : advection terms (upwind)
    A_diff : diffusion terms evaluated with Pe = 1 (central differences)
    b      : heat-flux contribution of the bottom wall (does not depend on theta)
    """
    u, dx, dy = g["u"], g["dx"], g["dy"]
    zeros = np.zeros_like(u)
    ones = np.ones_like(u)

    # Advection only
    A_adv, _ = _assemble_one(g,
                             a_W=u / dx, a_E=zeros, a_S=zeros, a_N=zeros, a_P=-u / dx,
                             wall_gradient=0.0)

    # Diffusion only, with Pe = 1
    D_x = epsilon / dx**2
    D_y = 1 / (epsilon * dy**2)
    A_diff, b = _assemble_one(g,
                              a_W=D_x * ones, a_E=D_x * ones, a_S=D_y * ones, a_N=D_y * ones,
                              a_P=(-2 * D_x - 2 * D_y) * ones,
                              wall_gradient=1.0 / Pe_nom)   # G = Pe/Pe_nom with Pe = 1

    return A_adv, A_diff, b


# -------- Time stepping (implicit Euler) --------

def build_M(theta, A_adv, A_diff, dt):
    """M(theta) = I - dt * (A_adv + theta * A_diff)."""
    N = A_adv.shape[0]
    return sp.identity(N, format="csr") - dt * (A_adv + theta * A_diff)


def step(T, theta, A_adv, A_diff, b, dt):
    """One implicit Euler step: solve M(theta) T_new = T + dt b."""
    M = build_M(theta, A_adv, A_diff, dt)
    return spla.spsolve(M.tocsc(), T + dt * b)


# -------- Full field, saving --------

def full_field(T_vec, g):
    """
    Put the unknown vector back on the full grid and add the known inlet values.
    Returns an array of shape (N_y + 1, N_x + 1), indexed [j, i] (rows = y, columns = x).
    """
    N_x, N_y = g["N_x"], g["N_y"]
    T_full = np.zeros((N_y + 1, N_x + 1))
    T_full[:, 1:] = T_vec.reshape(N_y + 1, N_x)
    T_full[:, 0] = 0.0                     # inlet
    return T_full


def bulk_temperature(T_full, g):
    """Velocity-weighted (mixed-mean) temperature along x."""
    u, y = g["u"], g["y"]
    return np.trapezoid(u[:, None] * T_full, y, axis=0) / np.trapezoid(u, y)


def save_frame(path, n, t, **fields):
    """
    Save one time step to `path/frame_<n>.npz`.
    """
    import os
    os.makedirs(path, exist_ok=True)
    np.savez(os.path.join(path, f"frame_{n:06d}.npz"), n=n, t=t, **fields)