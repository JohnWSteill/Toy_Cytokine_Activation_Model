from scipy.integrate import solve_ivp
import numpy as np
import pandas as pd


# Population-level constants (universal across patients)
D1_POPULATION = 0.2  # Deactivation rate constant
D2_POPULATION = 0.1  # Cytokine decay/clearance rate
K_C = 1.0  # Half-saturation constant (scaled)


def ode_system(t, y, k1, k2, d1=D1_POPULATION, d2=D2_POPULATION, K_C=K_C):
    A, C = y
    dA_dt = k1 * C / (K_C + C) - d1 * A
    dC_dt = k2 * A - d2 * C
    return [dA_dt, dC_dt]


def create_synthetic_data(
    A_0=1.0,
    C_0=0.0,
    k1=0.5,
    k2=0.3,
    d1=D1_POPULATION,
    d2=D2_POPULATION,
    dt=0.1,
    noise_level=0.01,
    num_samples=100,
):
    """
    Generate synthetic time-series data from the immune activation model.

    Args:
        A_0: Initial activation level
        C_0: Initial cytokine concentration
        k1: Activation rate constant (patient-specific)
        k2: Cytokine production rate (patient-specific)
        d1: Deactivation rate constant (default: population constant)
        d2: Cytokine clearance rate (default: population constant)
        dt: Time step between samples
        noise_level: Standard deviation of Gaussian noise
        num_samples: Number of time points to generate

    Returns:
        DataFrame with columns ['time', 'A', 'C']
    """

    t_max = dt * (num_samples - 1)

    solution = solve_ivp(
        lambda t, y: ode_system(t, y, k1, k2, d1, d2),
        t_span=(0, t_max),
        y0=[A_0, C_0],
        t_eval=np.linspace(0, t_max, num_samples),
    )

    A = solution.y[0] + np.random.normal(0, noise_level, size=num_samples)
    C = solution.y[1] + np.random.normal(0, noise_level, size=num_samples)
    return pd.DataFrame({"time": solution.t, "A": A, "C": C})


def fit_parameters(data, d1=D1_POPULATION, d2=D2_POPULATION):
    """
    Fit patient-specific parameters (k1, k2) to observed data.

    Decay rates (d1, d2) are treated as fixed population constants.

    Args:
        data: DataFrame with columns ['time', 'A', 'C']
        d1: Deactivation rate constant (fixed)
        d2: Cytokine clearance rate (fixed)

    Returns:
        Tuple of (k1, k2) fitted parameters
    """
    from scipy.optimize import least_squares

    def residuals(params, t, A_obs, C_obs):
        k1, k2 = params
        sol = solve_ivp(
            lambda t, y: ode_system(t, y, k1, k2, d1, d2),
            t_span=(t.min(), t.max()),
            y0=[A_obs[0], C_obs[0]],
            t_eval=t,
        )
        A_sim, C_sim = sol.y
        return np.concatenate([(A_sim - A_obs), (C_sim - C_obs)])

    initial_guess = [0.4, 0.3]  # k1, k2
    result = least_squares(
        residuals,
        initial_guess,
        args=(data["time"].values, data["A"].values, data["C"].values),
        bounds=(0, np.inf),
        ftol=1e-10,
        xtol=1e-10,
        max_nfev=5000,
    )
    return tuple(result.x)  # Returns fitted parameters (k1, k2)
