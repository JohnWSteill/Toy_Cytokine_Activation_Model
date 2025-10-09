from scipy.integrate import solve_ivp
import numpy as np
import pandas as pd


# Population-level constants (universal across patients)
D1_POPULATION = 0.2  # Deactivation rate constant
D2_POPULATION = 0.1  # Cytokine decay/clearance rate
K_C = 1.0  # Half-saturation constant (scaled)

# Default initial conditions (scaled to [0,1] range)
A_0_DEFAULT = 0.1  # Start with low activation
C_0_DEFAULT = 0.6


def ode_system(t, y, k1, k2, d1=D1_POPULATION, d2=D2_POPULATION, K_C=K_C):
    A, C = y
    dA_dt = k1 * C / (K_C + C) - d1 * A
    dC_dt = k2 * A - d2 * C
    return [dA_dt, dC_dt]


def create_synthetic_data(
    A_0=A_0_DEFAULT,
    C_0=C_0_DEFAULT,
    k1=0.5,
    k2=0.3,
    d1=D1_POPULATION,
    d2=D2_POPULATION,
    dt=0.1,
    noise_level=0.01,
    num_samples=100,
    random_seed=None,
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
        random_seed: Random seed for reproducibility (if None, no seed set)

    Returns:
        DataFrame with columns ['time', 'A', 'C']
    """
    if random_seed is not None:
        np.random.seed(random_seed)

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


def perform_cohort_study(
    num_patients=100,
    jitter=0.2,
    k1_mean=0.5,
    k2_mean=0.3,
    d1=D1_POPULATION,
    d2=D2_POPULATION,
    dt=0.1,
    noise_level=0.05,
    num_samples=100,
    random_seed=42,
):
    """
    Perform a virtual cohort study of patients with jittered parameters.

    Args:
        num_patients: Number of simulated patients
        jitter: Fractional jitter to apply to k1 and k2 (e.g., 0.2 for ±20%)
        k1_mean: Mean activation rate constant
        k2_mean: Mean cytokine production rate
        d1: Deactivation rate constant (fixed)
        d2: Cytokine clearance rate (fixed)
        dt: Time step between samples
        noise_level: Standard deviation of Gaussian noise
        num_samples: Number of time points to generate
        random_seed: Random seed for reproducibility

    Returns:
        Timecourse DataFrame with columns ['patient_id', 'time', 'A', 'C']
        Fitting performance summary statistics: rmse for (k1,k2)
    """
    # Set seed once at the start
    if random_seed is not None:
        np.random.seed(random_seed)

    cohort_data = []
    fit_error_sq = np.zeros((num_patients, 1))

    for patient_id in range(num_patients):
        # Jitter parameters for each patient
        k1_jittered = k1_mean * (1 + np.random.uniform(-jitter, jitter))
        k2_jittered = k2_mean * (1 + np.random.uniform(-jitter, jitter))

        # Generate synthetic data for the patient (no seed per patient)
        patient_data = create_synthetic_data(
            k1=k1_jittered,
            k2=k2_jittered,
            d1=d1,
            d2=d2,
            dt=dt,
            noise_level=noise_level,
            num_samples=num_samples,
            random_seed=None,  # Don't set seed per patient
        )
        patient_data["patient_id"] = patient_id
        cohort_data.append(patient_data)
        # Fit parameters to the synthetic data
        k1_fit, k2_fit = fit_parameters(patient_data, d1=d1, d2=d2)
        fit_error_sq[patient_id, 0] = (k1_fit - k1_jittered) ** 2 + (
            k2_fit - k2_jittered
        ) ** 2

    # Concatenate all patient data into one DataFrame
    cohort_data = pd.concat(cohort_data, ignore_index=True)

    return fit_error_sq.mean() ** 0.5, cohort_data


def plot_fan(
    data,
    rms_error,
    value_col,
    k1_mean,
    k2_mean,
    d1,
    d2,
    time_col="time",
    group_col="patient_id",
    file_name="fan_plot.png",
):
    import matplotlib.pyplot as plt

    # Create new figure for each plot
    plt.figure(figsize=(10, 6))

    summary = (
        data.groupby(time_col)[value_col]
        .agg(
            median="median",
            q1=lambda x: np.percentile(x, 25),
            q3=lambda x: np.percentile(x, 75),
        )
        .reset_index()
    )

    plt.fill_between(
        summary[time_col],
        summary["q1"],
        summary["q3"],
        color="lightblue",
        alpha=0.5,
        label="IQR (25-75%)",
    )
    plt.plot(
        summary[time_col],
        summary["median"],
        color="blue",
        linewidth=2,
        label="Median",
    )
    plt.xlabel("Time")
    plt.ylabel(value_col)
    plt.title(f"Virtual Cohort: {value_col}(t)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Add parameter info box
    param_text = "Parameters:\n"
    param_text += f"k₁ = {k1_mean:.3f} (fitted)\n"
    param_text += f"k₂ = {k2_mean:.3f} (fitted)\n"
    param_text += f"d₁ = {d1:.3f} (fixed)\n"
    param_text += f"d₂ = {d2:.3f} (fixed)\n"
    param_text += f"RMSE = {rms_error:.4f}"

    plt.text(
        0.02,
        0.98,
        param_text,
        transform=plt.gca().transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()
    plt.savefig(file_name, dpi=150)
    plt.close()  # Close figure to prevent overlap


if __name__ == "__main__":
    # Parameters - scaled so equilibrium stays in [0,1]
    # For steady state: A ≈ k2/d2 * C, C ≈ k1/(d1+...)
    # Keep k1, k2 < d1, d2 to prevent unbounded growth
    k1_mean = 0.15  # Reduced from 0.5
    k2_mean = 0.08  # Reduced from 0.3
    d1 = D1_POPULATION
    d2 = D2_POPULATION

    rmse, cohort_data = perform_cohort_study(
        num_patients=200,  # More patients for smoother statistics
        k1_mean=k1_mean,
        k2_mean=k2_mean,
        d1=d1,
        d2=d2,
        noise_level=0.01,  # Lower noise for cleaner signals
    )
    print(f"Cohort fitting RMSE (k1,k2): {rmse:.4f}")

    plot_fan(
        cohort_data,
        rmse,
        value_col="A",
        k1_mean=k1_mean,
        k2_mean=k2_mean,
        d1=d1,
        d2=d2,
        file_name="fan_plot_A.png",
    )
    plot_fan(
        cohort_data,
        rmse,
        value_col="C",
        k1_mean=k1_mean,
        k2_mean=k2_mean,
        d1=d1,
        d2=d2,
        file_name="fan_plot_C.png",
    )
