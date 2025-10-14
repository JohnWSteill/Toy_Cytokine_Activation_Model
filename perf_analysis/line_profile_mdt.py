#!/usr/bin/env python3
"""
Line profiler script for Medical Digital Twin.

This script uses line_profiler to show line-by-line timing within functions.
Much more useful than cProfile for actual optimization work.
"""

from mdt_toy import perform_cohort_study, D1_POPULATION, D2_POPULATION


def profile_cohort_study_line():
    """Profile the cohort study for line-level analysis."""
    print("Running cohort study for line profiling...")

    # Use smaller cohort for detailed line profiling
    k1_mean = 0.15
    k2_mean = 0.08
    d1 = D1_POPULATION
    d2 = D2_POPULATION

    rmse, cohort_simulations = perform_cohort_study(
        num_patients=50,  # Larger cohort for measurable line profiling
        k1_mean=k1_mean,
        k2_mean=k2_mean,
        d1=d1,
        d2=d2,
        noise_level=0.01,
        random_seed=42,
    )

    print(f"Completed cohort study with RMSE: {rmse:.4f}")
    return rmse, cohort_simulations


if __name__ == "__main__":
    print("Medical Digital Twin - Line Profiling")
    print("=" * 50)
    print("Run with: kernprof -l -v perf_analysis/line_profile_mdt.py")
    print("=" * 50)

    result = profile_cohort_study_line()
    print("\nLine profiling complete!")
