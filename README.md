# Minimal Mechanistic Modeling In## Cohort Study

We will perform a virtual cohort study of 100 "patients."

For each simulated patient, the parameters ($k_1$, $k_2$) will be sampled from a population distribution with ±33% variability to represent individual differences in activation and cytokine production rates. Synthetic observation noise will be added, and each patient's parameters will then be re-estimated by solving the inverse fitting problem.

We will summarize the fitting performance across the cohort and visualize population trends using fan plots, showing the median and interquartile range (IQR) trajectories for both activation and cytokine concentration. Exercise

Brief: Create a demo that explores concepts in creating a Medical Digital Twin (MDT).

## Plan

I would like to explore coding a minimal Activation/Cytokine feedback model.


## Model

The toy immune-activation model consists of two coupled ordinary differential equations:

$\frac{dA}{dt} = k_1 \, \frac{C}{K_C + C} - d_1 A$

$\frac{dC}{dt} = k_2 A - d_2 C$

where:

- $A(t)$ is the **activation level** of an immune-cell population (0 = resting, 1 = fully active).  
- $C(t)$ is the **cytokine concentration** driving activation.  
- $K_C$ is the **half-saturation constant**, describing cytokine sensitivity (fixed at 1.0).
- $k_1$ is the **activation rate constant** (patient-specific, fitted).  
- $d_1$ is the **deactivation rate constant** (population constant, fixed at 0.2).  
- $k_2$ is the **cytokine production rate** per unit activation (patient-specific, fitted).  
- $d_2$ is the **cytokine decay/clearance rate** (population constant, fixed at 0.1).

### Model Assumptions

**Fixed (population) parameters:** Decay/clearance rates ($d_1$, $d_2$) are assumed universal across patients, representing fundamental biological processes.

**Fitted (patient-specific) parameters:** Activation/production rates ($k_1$, $k_2$) capture individual immune response characteristics and are personalized via data fitting.

## Cohort Study

We will perform a virtual cohort study of 100 “patients.”

For each simulated patient, the parameters ($k_1$, $k_2$) will be randomly jittered by ±20 % to represent individual variability in activation and cytokine production rates. Synthetic observation noise will be added, and each patient’s parameters will then be re-estimated by solving the inverse fitting problem.

We will summarize the fitting performance across the cohort and visualize population trends using fan plots, showing the median and interquartile range (IQR) trajectories for both activation and cytokine concentration.
 
