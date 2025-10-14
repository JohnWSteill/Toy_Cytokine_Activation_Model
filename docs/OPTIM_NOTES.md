# Profiling and Optimization Notes

We use this codebase as a case study in performance tuning.  First we profile, then we look for improvements in three areas: 
* Efficiency: minimize unnecessary work inside critical loops. 
* Parallelism: exploit independent tasks to use multiple cores.
* Compilation: offload hot numeric kernels to compiled code when pure Python becomes the bottleneck. 

Each step is meant to demonstrate practical, measurable gains.

## Profiling

### cProfile Results 

We first examine the built-in `cProfile` module to examine the Cumulative Time View.


| ncalls | cumtime | filename:lineno(function)                  |
| ------ | ------- | ------------------------------------------ |
| 1      | 1.075   | profile_mdt.py:14(profile_cohort_study)    |
| 1      | 1.075   | mdt_toy.py:160(perform_cohort_study)       |
| 100    | 1.042   | mdt_toy.py:121(fit_parameters)             |
| 100    | 1.041   | _util.py:684(inner)                        |
| 100    | 1.041   | least_squares.py:266(least_squares)        |
| 100    | 0.925   | trf.py:113(trf)                            |
| 100    | 0.924   | trf.py:206(trf_bounds)                     |
| 2860   | 0.865   | ivp.py:159(solve_ivp)                      |
| 2760   | 0.860   | _differentiable_functions.py:413(__call__) |
| 2760   | 0.856   | least_squares.py:262(__call__)             |
| 2760   | 0.854   | mdt_toy.py:136(residuals)                  |


The cumulative time view shows the classic problem with cProfile's hierarchical reporting:
- Everything appears to take "all the time" because cumulative time includes time spent in called functions
- `profile_cohort_study` shows 1.075s because it calls everything else
- `perform_cohort_study` also shows 1.075s for the same reason
- This makes it hard to identify where actual CPU work is happening

This is exactly why line_profiler is needed for optimization - we need to see line-by-line timing within functions, not just call hierarchy.

## Line_Profiler Results

Using line_profiler, we can see the actual time spent on each line within key functions. The table below shows the key bottlenecks identified:

| Function:Line#           | Time (ms) | Hits   | Comments                                 |
| ------------------------ | --------- | ------ | ---------------------------------------- |
| perform_cohort_study:229 | 1,480     | 50     | fit_parameters call - primary bottleneck |
| fit_parameters:151       | 1,390     | 1,383  | least_squares call dominates fitting     |
| fit_parameters:141       | 1,220     | 1,383  | solve_ivp call dominates fitting         |
| ode_system:58            | 30.2      | 44,602 | Tuple unpacking A, C = y                 |
| ode_system:59            | 18.5      | 44,602 | dA_dt calculation                        |
| ode_system:60            | 14.6      | 44,602 | dC_dt calculation                        |

**Key Insights**

1. **Primary Bottleneck**: 1.48 seconds (97% of total execution time) spent in `fit_parameters` calls
2. **ODE Solver Dominance**: 1.22-1.23 seconds spent in `solve_ivp` calls across ~1,400 invocations  
3. **High-Frequency Overhead**: `ode_system` called 44,602 times with 80ms total overhead from Python operations
4. **Optimization Targets**: 
   - **High Impact**: Reduce `solve_ivp` calls or improve solver efficiency
   - **Parallelization**: Patient simulation fitting is embarrassingly parallel 


## Optimization Strategies

### 1. Minimizing solve_ivp Computational Cost

The primary bottleneck is the ~1,400 `solve_ivp` calls consuming 1.22 seconds. Several strategies could dramatically reduce this overhead:

**Solver Selection**: Currently using the default solver (likely RK45), but our smooth ODE system might benefit from higher-order methods like DOP853 for better accuracy per step, or implicit solvers like Radau for stiff systems. The cytokine dynamics could exhibit stiffness depending on parameter ranges.

**Smarter Initial Guesses**: The current initial guess `[0.4, 0.3]` is static. We could implement adaptive guessing based on trajectory characteristics - if early timepoints show rapid activation, bias toward higher k1; if cytokine levels plateau quickly, bias toward higher k2. Even simple heuristics like "trajectories above median → increase k1 by 20%" could reduce optimization iterations.

**Relaxed Convergence Tolerances**: The current `ftol=1e-10, xtol=1e-10` is overkill for noisy data. In the presence of measurement noise (0.05 standard deviation), converging to machine precision is counterproductive. Relaxing to `ftol=1e-6` could significantly reduce solver calls while maintaining fit quality for the underlying pedagogical exercise.

**Additional Considerations**: Parameter bounds could be tightened based on biological constraints, and we could cache/reuse trajectory computations for similar parameter sets during the optimization search.

### 2. Parallelization Strategies

The cohort study represents a textbook embarrassingly parallel problem - each patient's parameter fitting is completely independent, requiring no communication between processes. With 50 patients taking ~30ms each for parameter fitting, we have an ideal workload for multiprocessing acceleration.

**Library Selection**: Python's `multiprocessing.Pool` would be the most straightforward approach, using `Pool.map()` to distribute patient data across available CPU cores. For more sophisticated control, we could use `concurrent.futures.ProcessPoolExecutor` which provides better exception handling and cleaner interface. The `joblib` library is another excellent option, specifically designed for scientific computing parallelization with features like memory mapping for large datasets and automatic load balancing.

**Implementation Strategy**: The current `perform_cohort_study()` loop would be refactored to create a list of patient simulation data, then use `pool.map(fit_single_patient, patient_data_list)` where `fit_single_patient()` encapsulates the `fit_parameters()` call for one patient. Since each worker process needs access to the ODE system and fitting functions, we'd need to ensure proper module imports in the worker processes. The main process would collect results and compute the final RMSE. On a modern multi-core machine, this could provide near-linear speedup (4x on 4 cores, 8x on 8 cores) since the computational work far exceeds the inter-process communication overhead.


