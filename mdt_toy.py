from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
import numpy as np
import pandas as pd


# Population constants (fixed across all patients)
D1_POPULATION = 0.2  # Deactivation rate constant
D2_POPULATION = 0.1  # Cytokine decay/clearance rate
K_C = 1.0  # Half-saturation constant (scaled)

# Default initial conditions
A_0_DEFAULT = 0.1
C_0_DEFAULT = 0.6


def ode_system(t, y, k1, k2, d1=D1_POPULATION, d2=D2_POPULATION, K_C=K_C):
    """
    Coupled ODEs for immune activation and cytokine dynamics.

    Implements:
        dA/dt = k1 * C/(K_C + C) - d1 * A
        dC/dt = k2 * A - d2 * C

    Args:
        t: Time (required by solve_ivp, not used in autonomous system)
        y: State vector [A, C]
        k1: Activation rate constant
        k2: Cytokine production rate constant
        d1: Deactivation rate constant
        d2: Cytokine clearance rate constant
        K_C: Half-saturation constant for Michaelis-Menten kinetics

    Returns:
        List of derivatives [dA/dt, dC/dt]
    """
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

    initial_guess = [0.4, 0.3]
    result = least_squares(
        residuals,
        initial_guess,
        args=(data["time"].values, data["A"].values, data["C"].values),
        bounds=(0, np.inf),
        ftol=1e-10,
        xtol=1e-10,
        max_nfev=5000,
    )
    return tuple(result.x)


def perform_cohort_study(
    num_patients=100,
    param_variability=0.33,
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
    Perform a virtual cohort study of patients with variable parameters.

    Args:
        num_patients: Number of simulated patients
        param_variability: Fractional parameter variability
                          (e.g., 0.2 for ±20%)
        k1_mean: Mean activation rate constant
        k2_mean: Mean cytokine production rate
        d1: Deactivation rate constant (fixed)
        d2: Cytokine clearance rate (fixed)
        dt: Time step between samples
        noise_level: Standard deviation of Gaussian noise
        num_samples: Number of time points to generate
        random_seed: Random seed for reproducibility

    Returns:
        Tuple: (rmse, cohort_data)
            - rmse: Root mean squared error of parameter fits
            - cohort_data: DataFrame with ['patient_id', 'time', 'A', 'C']
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    cohort_data = []
    fit_error_sq = np.zeros((num_patients, 1))

    for patient_id in range(num_patients):
        k1_patient = k1_mean * (
            1 + np.random.uniform(-param_variability, param_variability)
        )
        k2_patient = k2_mean * (
            1 + np.random.uniform(-param_variability, param_variability)
        )

        patient_data = create_synthetic_data(
            k1=k1_patient,
            k2=k2_patient,
            d1=d1,
            d2=d2,
            dt=dt,
            noise_level=noise_level,
            num_samples=num_samples,
            random_seed=None,
        )
        patient_data["patient_id"] = patient_id
        cohort_data.append(patient_data)

        k1_fit, k2_fit = fit_parameters(patient_data, d1=d1, d2=d2)
        fit_error_sq[patient_id, 0] = (k1_fit - k1_patient) ** 2 + (
            k2_fit - k2_patient
        ) ** 2

    cohort_data = pd.concat(cohort_data, ignore_index=True)

    return fit_error_sq.mean() ** 0.5, cohort_data


def plot_combined_fan(
    data,
    rms_error,
    k1_mean,
    k2_mean,
    d1,
    d2,
    time_col="time",
    file_name="fan_plot_combined.png",
):
    """
    Plot activation and cytokine trajectories with population statistics.

    Creates a fan plot showing median and IQR (25-75%) for both A(t) and C(t)
    across a virtual patient cohort.

    Args:
        data: DataFrame with columns ['patient_id', 'time', 'A', 'C']
        rms_error: RMSE of parameter fitting across cohort
        k1_mean, k2_mean: Mean activation/production rate constants
        d1, d2: Fixed deactivation/clearance rate constants
        time_col: Name of time column in data
        file_name: Output filename for figure
    """
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))

    colors = {"A": "blue", "C": "red"}
    linestyles = {"A": "-", "C": "--"}

    for value_col in ["A", "C"]:
        summary = (
            data.groupby(time_col)[value_col]
            .agg(
                median="median",
                q1=lambda x: np.percentile(x, 25),
                q3=lambda x: np.percentile(x, 75),
            )
            .reset_index()
        )

        color = colors[value_col]

        plt.fill_between(
            summary[time_col],
            summary["q1"],
            summary["q3"],
            color=color,
            alpha=0.2,
            label=f"{value_col} IQR (25-75%)",
        )

        plt.plot(
            summary[time_col],
            summary["median"],
            color=color,
            linewidth=2.5,
            linestyle=linestyles[value_col],
            label=f"{value_col} Median",
        )

    plt.xlabel("Time")
    plt.ylabel("Concentration (dimensionless)")
    plt.title("Virtual Cohort: Activation (A) and Cytokine (C) Dynamics")
    plt.legend(loc="upper right", framealpha=0.9)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 10)

    param_text = "Parameters:\n"
    param_text += f"k₁ = {k1_mean:.3f}\n"
    param_text += f"k₂ = {k2_mean:.3f}\n"
    param_text += f"d₁ = {d1:.3f}\n"
    param_text += f"d₂ = {d2:.3f}\n"
    param_text += f"RMSE = {rms_error:.4f}"

    plt.text(
        0.98,
        0.80,
        param_text,
        transform=plt.gca().transAxes,
        fontsize=9,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plt.tight_layout()
    plt.savefig(file_name, dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    k1_mean = 0.15
    k2_mean = 0.08
    d1 = D1_POPULATION
    d2 = D2_POPULATION

    rmse, cohort_data = perform_cohort_study(
        num_patients=200,
        k1_mean=k1_mean,
        k2_mean=k2_mean,
        d1=d1,
        d2=d2,
        noise_level=0.01,
    )
    print(f"Cohort fitting RMSE (k1,k2): {rmse:.4f}")

    plot_combined_fan(
        cohort_data,
        rmse,
        k1_mean=k1_mean,
        k2_mean=k2_mean,
        d1=d1,
        d2=d2,
        file_name="fan_plot_combined.png",
    )
