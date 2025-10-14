#!/usr/bin/env python3
"""
Profiling script for Medical Digital Twin codebase.

This script uses cProfile to identify performance bottlenecks in the
cohort study simulation, which is the most computationally intensive part.
"""

import cProfile
import pstats
from mdt_toy import perform_cohort_study, D1_POPULATION, D2_POPULATION


def profile_cohort_study():
    """Profile the cohort study with realistic parameters."""
    print("Profiling cohort study (this may take a moment)...")

    # Use the same parameters as main()
    k1_mean = 0.15
    k2_mean = 0.08
    d1 = D1_POPULATION
    d2 = D2_POPULATION

    # Profile the cohort study
    rmse, cohort_simulations = perform_cohort_study(
        num_patients=100,  # Start with fewer patients for initial profiling
        k1_mean=k1_mean,
        k2_mean=k2_mean,
        d1=d1,
        d2=d2,
        noise_level=0.01,
        random_seed=42,  # For reproducible profiling
    )

    print(f"Completed cohort study with RMSE: {rmse:.4f}")
    return rmse, cohort_simulations


def run_profile():
    """Run profiling and display raw results.

    Shows why line_profiler is needed for optimization.
    """
    # Create a profiler
    profiler = cProfile.Profile()

    # Profile the cohort study
    profiler.enable()
    result = profile_cohort_study()
    profiler.disable()

    # Create stats object and show raw output
    stats = pstats.Stats(profiler)

    print("\n" + "=" * 70)
    print("cProfile Results - Top functions by cumulative time")
    print("=" * 70)
    print(
        "This shows the call hierarchy problem that leads us to line_profiler"
    )
    print("-" * 70)

    stats.sort_stats("cumulative")
    stats.print_stats(20)

    print("\n" + "=" * 70)
    print("cProfile Results - Top functions by total time (self-time)")
    print("=" * 70)
    print("This shows actual CPU work, but loses context of what calls what")
    print("-" * 70)

    stats.sort_stats("tottime")
    stats.print_stats(20)

    # Save detailed profile data
    profiler.dump_stats("cohort_profile.prof")
    print("\nDetailed profile saved to: cohort_profile.prof")
    print("View interactively with: python -m pstats cohort_profile.prof")

    return result


if __name__ == "__main__":
    print("Medical Digital Twin - Performance Profiling")
    print("=" * 50)

    result = run_profile()

    print("\nProfiling complete!")
    print("\nNext steps:")
    print("1. Examine the output above to identify bottlenecks")
    print("2. Look for functions with high cumulative time")
    print("3. Pay attention to solve_ivp and least_squares calls")
    print("4. Consider the number of calls vs time per call")
