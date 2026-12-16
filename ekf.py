"""
ekf.py -- extended Kalman filter for joint estimation of the temperature field and theta = 1/Pe.

Augmented state:      z = [T ; theta]                          size N + 1
Model:                T_{n+1}     = M(theta)^{-1} (T_n + dt b)
                      theta_{n+1} = theta_n                     (random walk, noise in Q)
Measurements:         y = H T + v = H_z z + v,   H_z = [H 0]     size m

Jacobian of the model:
    F = [ M^{-1}   s ]       s = dT_{n+1}/dtheta = dt M^{-1} A_diff T_{n+1}
        [ 0        1 ]

Simple version for small grids: M^{-1} is computed explicitly and F is built as a dense matrix.
"""

import numpy as np
from model import build_M


# -------- State vector helpers --------

def augment(T, theta):
    """z = [T ; theta]."""
    return np.append(T, theta)


def split(z):
    """z -> (T, theta)."""
    return z[:-1], z[-1]


def diag_cov(N, var_T, var_theta):
    """Diagonal covariance of the augmented state: var_T for every temperature, var_theta for theta."""
    return np.diag(np.append(np.full(N, var_T), var_theta))


# -------- Sensors and measurements --------

def sensor_nodes_from_x(x_sensors, g):
    """Indices i of the bottom-wall nodes closest to the given dimensionless positions x~."""
    i_nodes = [int(round(xs / g["dx"])) for xs in x_sensors]
    return [min(max(i, 1), g["N_x"]) for i in i_nodes]      # never the inlet node (i = 0)


def make_H(i_sensors, g):
    """
    Measurement matrices for sensors on the bottom wall (j = 0) at nodes i_sensors.

    H   : (m x N)      selects the sensor nodes from the temperature vector
    H_z : (m x N+1)    same for the augmented state, H_z = [H 0]
    """
    from model import idx
    m, N = len(i_sensors), g["N"]
    H = np.zeros((m, N))
    for r, i in enumerate(i_sensors):
        H[r, idx(i, 0, g["N_x"])] = 1.0
    H_z = np.hstack([H, np.zeros((m, 1))])
    return H, H_z


def measure(T_true, H, R, rng):
    """Synthetic noisy measurement y = H T_true + v,  v ~ N(0, R)."""
    v = rng.multivariate_normal(np.zeros(H.shape[0]), R)
    return H @ T_true + v


# -------- EKF steps --------

def jacobian(M_inv, T_next, A_diff, dt):
    """
    Jacobian F of the augmented model, evaluated at the current estimate.

    M_inv  : inverse of M(theta) at the current estimate (N x N)
    T_next : predicted temperature T_{n+1} (needed for the sensitivity s)
    Returns F (N+1 x N+1) and s (N,).
    """
    s = M_inv @ (dt * (A_diff @ T_next))             # s = dT_{n+1}/dtheta

    N = len(T_next)
    F = np.zeros((N + 1, N + 1))
    F[:N, :N] = M_inv                                # dT_{n+1}/dT_n
    F[:N, N] = s                                     # dT_{n+1}/dtheta
    F[N, N] = 1.0                                    # dtheta_{n+1}/dtheta_n
    return F, s


def predict(z, P, Q, A_adv, A_diff, b, dt):
    """
    Prediction step.
        z_minus = f(z)
        P_minus = F P F^T + Q
    Returns z_minus, P_minus, F.
    """
    T, theta = split(z)

    M = build_M(theta, A_adv, A_diff, dt)
    M_inv = np.linalg.inv(M.toarray())               # explicit inverse (fine for small grids)

    T_next = M_inv @ (T + dt * b)                    # model prediction
    z_minus = augment(T_next, theta)                 # theta is constant in the model

    F, _ = jacobian(M_inv, T_next, A_diff, dt)
    P_minus = F @ P @ F.T + Q
    return z_minus, P_minus, F


def update(z_minus, P_minus, y, H_z, R):
    """
    Correction step.
        S = H P- H^T + R              innovation covariance
        K = P- H^T S^{-1}             Kalman gain
        z = z- + K (y - H z-)
        P = (I - K H) P-
    Returns z, P, K, innovation, S.
    """
    innovation = y - H_z @ z_minus
    S = H_z @ P_minus @ H_z.T + R
    K = P_minus @ H_z.T @ np.linalg.inv(S)

    z = z_minus + K @ innovation
    P = (np.eye(len(z)) - K @ H_z) @ P_minus
    P = 0.5 * (P + P.T)                              # keep P symmetric (round-off)
    return z, P, K, innovation, S