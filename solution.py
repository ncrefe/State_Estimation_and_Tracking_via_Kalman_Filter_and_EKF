import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple

# =========================
# Kalman filter primitives (TASK 1 functions)
# =========================

def kalman_prediction(mu_prev, sigma_prev, psi, mu_p, sigma_p):
    mu_pred = mu_p + psi @ mu_prev
    sigma_pred = sigma_p + psi @ sigma_prev @ np.transpose(psi)

    if np.isnan(mu_pred).any() or np.isnan(sigma_pred).any():
        print("NaN detected in correction step!")

    return mu_pred, sigma_pred


def kalman_correction(x_t, mu_pred, sigma_pred, mu_m, phi, sigma_m):
    # Old regularization
    S = sigma_m + phi @ sigma_pred @ np.transpose(phi) + 1e-8 * np.eye(2)
    kalman_gain = sigma_pred @ phi.T @ np.linalg.pinv(S)

    # Update the predictions
    innovation = x_t - mu_m - phi @ mu_pred
    mu_t = mu_pred + kalman_gain @ innovation

    identity = np.eye(sigma_pred.shape[0])
    sigma_t = (identity - kalman_gain @ phi) @ sigma_pred
    sigma_t = 0.5 * (sigma_t + sigma_t.T)

    if np.isnan(mu_t).any() or np.isnan(sigma_t).any():
        print("NaN detected in correction step!")

    return mu_t, sigma_t


# =========================
# Lagged Kalman (TASK 2 functions)
# =========================

def run_lagged_kalman(observations, psi, phi, sigma_p, sigma_m, mu_p, mu_m, LAG_SIZE):
    # Get the total dim (multiply with 6 since that is the size of the state vector)
    total_dim = 6 * (LAG_SIZE + 1)

    # Change the state dimensionality and with that the matricies
    mu_t_l = np.append(
        np.array([-10, -150, 1, -2, 0, 0]),
        np.zeros(6 * LAG_SIZE)
    )
    sigma_t_l = np.eye(total_dim) * 0.1

    psi_l = np.zeros((total_dim, total_dim))
    psi_l[0:6, 0:6] = psi  # Old transition
    for i in range(1, LAG_SIZE + 1):
        psi_l[(i - 1) * 6:i * 6, i * 6:(i + 1) * 6] = np.eye(6)
        # Get I staircase pattern like in lecture slides

    # Lagged phi transition must be of shape (2, 36)
    phi_l = np.hstack((phi, np.zeros((2, 6 * LAG_SIZE))))

    # (sigma_p,0,0,..,0) => Shape (1,36)
    sigma_p_l = np.zeros((total_dim, total_dim))
    sigma_p_l[0:6, 0:6] = sigma_p

    mu_p_l = np.zeros(total_dim)

    kalman_states_l = []

    for x_t in observations:
        # We skip the data points which represent false measurments
        if np.isnan(x_t).any():
            continue

        mu_pred_l, sigma_pred_l = kalman_prediction(
            mu_t_l, sigma_t_l, psi_l, mu_p_l, sigma_p_l
        )

        mu_t_l, sigma_t_l = kalman_correction(
            x_t, mu_pred_l, sigma_pred_l, mu_m, phi_l, sigma_m
        )

        # Append the final prediction only of the state vector x_{t-LAG_Size}
        # so the first element (of the dimensionality of the state vector)
        kalman_states_l.append(mu_t_l[:6])

    return np.array(kalman_states_l)


def mse_vs_measurements(observations, estimates):
    # Computes MSE between estimated positions and measurements,
    # since we do not have the ground truth
    obs_valid = []
    est_valid = []

    idx = 0
    for x_t in observations:
        if np.isnan(x_t).any():
            continue
        obs_valid.append(x_t)
        est_valid.append(estimates[idx, :2])
        idx += 1

    obs_valid = np.array(obs_valid)
    est_valid = np.array(est_valid)

    diff = est_valid - obs_valid
    return np.mean(np.sum(diff**2, axis=1))


# =========================
# EKF (TASK 3 functions)
# =========================

def simulate_unicycle(T=200, dt=0.1):
    x = np.zeros((T, 4))
    x[0] = np.array([0, 0, 0, 1])

    eps = np.array([0.001, 0.001, 0.001, 0.001])

    for t in range(1, T):
        theta = x[t-1, 2]
        v = x[t-1, 3]

        theta_new = theta + 0.6 * np.sin(0.2 * t * dt) * dt

        x[t, 0] = x[t-1, 0] + dt * v * np.cos(theta) + eps[0]
        x[t, 1] = x[t-1, 1] + dt * v * np.sin(theta) + eps[1]
        x[t, 2] = theta_new + eps[2]
        x[t, 3] = v + eps[3]

    return x


def generate_measurements(states, delta=np.array([0.005, 0.005])):
    # randn draws from [0,1] so this will give us the correct noise when multiplied with delta value
    noise = np.random.randn(*states[:, :2].shape) * delta
    return states[:, :2] + noise


def g(x, dt):
    x_new = np.zeros_like(x)
    x_new[0] = x[0] + dt * x[3] * np.cos(x[2])
    x_new[1] = x[1] + dt * x[3] * np.sin(x[2])
    x_new[2] = x[2]
    x_new[3] = x[3]
    # return matrix of the mapping
    return x_new


def jacobian_g(x, dt):
    theta, v = x[2], x[3]
    return np.array([
        [1, 0, -dt * v * np.sin(theta), dt * np.cos(theta)],
        [0, 1,  dt * v * np.cos(theta), dt * np.sin(theta)],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])


def ekf(states, measurements, dt):
    T = len(measurements)

    mu = np.zeros((T, 4))
    mu[0] = np.array([0, 0, 0, 1])

    Sigma = np.eye(4) * 0.1

    Q = np.eye(4) * 0.001
    R = np.eye(2) * 0.005**2
    H = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]])

    for t in range(1, T):
        # Prediction
        mu_pred = g(mu[t-1], dt)
        G = jacobian_g(mu[t-1], dt)
        Sigma_pred = G @ Sigma @ G.T + Q

        if np.isnan(mu_pred).any() or np.isnan(Sigma_pred).any():
            print("NaN detected in correction step!")

        # Update
        y = measurements[t] - H @ mu_pred
        S = H @ Sigma_pred @ H.T + R
        K = Sigma_pred @ H.T @ np.linalg.inv(S)

        if np.isnan(mu_pred).any() or np.isnan(Sigma_pred).any():
            print("NaN detected in correction step!")

        mu[t] = mu_pred + K @ y
        Sigma = (np.eye(4) - K @ H) @ Sigma_pred

    return mu


# =========================
# Visualization
# =========================

def visualize_estimates_and_truth(observations, kalman_estimates):
    plt.figure(figsize=(10, 6))
    # Plot observations
    plt.scatter(
        observations[:, 0],
        observations[:, 1],
        c='red',
        s=10,
        alpha=0.4,
        label='Noisy Observations'
    )
    plt.plot(
        kalman_estimates[:, 0],
        kalman_estimates[:, 1],
        color='blue',
        linewidth=2,
        label='Kalman Filter Estimate'
    )

    plt.title('Kalman Filter Spatial Results: $X$ vs $Y$ Position')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.show()



def main():
    # Load observations # 1
    observations = np.load("data/observations.npy")  # Shape: (N, 2)

    # Transition Matrix
    dt = 0.1
    psi = np.array([
        [1, 0, dt, 0, dt**2 / 2, 0],
        [0, 1, 0, dt, 0, dt**2 / 2],
        [0, 0, 1, 0, dt, 0],
        [0, 0, 0, 1, 0, dt],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
    ])

    # Measurment Matrix
    phi = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0]
    ])

    # Noise Models
    s_p = 0.001
    sigma_p = np.eye(6) * s_p
    s_m = 0.05
    sigma_m = np.diag([s_m**2, s_m**2])

    # Bias terms
    mu_p = np.zeros(6)
    mu_m = np.zeros(2)

    # Inital State
    mu_t = np.array([-10, -150, 1, -2, 0, 0])
    # Just a guess not given
    sigma_t = np.eye(6) * 0.1

    # TASK 1
    kalman_states = []
    for x_t in observations:
        # We skip the data points which represent false measurments
        if np.isnan(x_t).any():
            continue

        mu_pred, sigma_pred = kalman_prediction(mu_t, sigma_t, psi, mu_p, sigma_p)
        mu_t, sigma_t = kalman_correction(x_t, mu_pred, sigma_pred, mu_m, phi, sigma_m)
        kalman_states.append(mu_t)

    kalman_estimates = np.array(kalman_states)
    visualize_estimates_and_truth(observations, kalman_estimates)

    # TASK 2
    LAG_SIZES = [0, 1, 2, 3, 5, 8, 10]
    mse_values = []

    for L in LAG_SIZES:
        estimates_l = run_lagged_kalman(
            observations, psi, phi, sigma_p, sigma_m, mu_p, mu_m, L
        )
        mse = mse_vs_measurements(observations, estimates_l)
        mse_values.append(mse)

    # MSE plot
    plt.figure(figsize=(8, 5))
    plt.plot(LAG_SIZES, mse_values, marker='o')
    plt.xlabel("Lag size")
    plt.ylabel("Mean Squared Error (vs measurements)")
    plt.title("Effect of Lag Size on Estimation Accuracy")
    plt.grid(True)
    plt.show()

    # TASK 3
    states = simulate_unicycle()
    measurements = generate_measurements(states)
    estimates = ekf(states, measurements, dt=0.1)

    plt.figure(figsize=(8, 6))
    plt.scatter(measurements[:, 0], measurements[:, 1], s=10, alpha=0.4, label="Measurements")
    plt.plot(estimates[:, 0], estimates[:, 1],
             label=r"EKF estimate with $\delta=[0.005,0.005]$")
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Unicycle EKF")
    plt.grid()
    plt.show()

    measurements = generate_measurements(states, np.array([0.05, 0.05]))
    estimates = ekf(states, measurements, dt=0.1)

    plt.figure(figsize=(8, 6))
    plt.scatter(measurements[:, 0], measurements[:, 1], s=10, alpha=0.4, label="Measurements")
    plt.plot(estimates[:, 0], estimates[:, 1],
             label=r"EKF estimate with $\delta=[0.05,0.05]$")
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Unicycle EKF")
    plt.grid()
    plt.show()


if __name__ == "__main__":
    main()
