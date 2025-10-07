from scipy.integrate import solve_ivp
import numpy as np
import pandas as pd


def ode_system(t, y, k1, d1, k2, d2, K_C=1.0):
    A, C = y
    dA_dt = k1 * C / (K_C + C) - d1 * A
    dC_dt = k2 * A - d2 * C
    return [dA_dt, dC_dt]


def create_synthetic_data(
    A_0=1.0,
    C_0=0.0,
    k1=0.5,
    d1=0.1,
    k2=0.3,
    d2=0.05,
    dt=0.1,
    noise_level=0.01,
    num_samples=100,
):
    """
    TODO:
    * Docstring
    * Add input checks
    * Use random seed for reproducibility
    * Add explanation for K_C scaling choice
    * Add type hints
    """

    t_max = dt * (num_samples - 1)

    solution = solve_ivp(
        lambda t, y: ode_system(t, y, k1, d1, k2, d2, K_C=1.0),
        t_span=(0, t_max),
        y0=[A_0, C_0],
        t_eval=np.linspace(0, t_max, num_samples),
    )

    A = solution.y[0] + np.random.normal(0, noise_level, size=num_samples)
    C = solution.y[1] + np.random.normal(0, noise_level, size=num_samples)
    return pd.DataFrame({"time": solution.t, "A": A, "C": C})


def fit_parameters(data):
    from scipy.optimize import least_squares

    def residuals(params, t, A_obs, C_obs):
        k1, d1, k2, d2 = params
        sol = solve_ivp(
            lambda t, y: ode_system(t, y, k1, d1, k2, d2, K_C=1.0),
            t_span=(t.min(), t.max()),
            y0=[A_obs[0], C_obs[0]],
            t_eval=t,
        )
        A_sim, C_sim = sol.y
        return np.concatenate([(A_sim - A_obs), (C_sim - C_obs)])

    initial_guess = [0.4, 0.1, 0.2, 0.05]
    result = least_squares(
        residuals,
        initial_guess,
        args=(data["time"].values, data["A"].values, data["C"].values),
        bounds=(0, np.inf),
        ftol=1e-10,  # Tighter convergence
        xtol=1e-10,
        max_nfev=5000,
    )
    return result.x  # Returns fitted parameters (k1, d1, k2, d2)
