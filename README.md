# Minimal Mechanistic Mode- $k_2$ is the **cytokine production rate** per unit activation.  
- $d_2$ is the **cytokine decay/clearance rate**.view Exercise

Brief: Create a demo that explores concepts in creating a Medical Digital Twin (MDT).

## Workflow

1. ✅ Implement ODE model and generate synthetic data
2. Fit parameters (k1, d1, k2, d2) to synthetic patient time-course using `scipy.optimize`
3. Run virtual cohort: Monte Carlo simulation with ±20% parameter variability
4. Visualize: Patient fit + cohort uncertainty bands (median, IQR)

## Model

The toy immune-activation model consists of two coupled ordinary differential equations:

$\frac{dA}{dt} = k_1 \, \frac{C}{K_C + C} - d_1 A$

$\frac{dC}{dt} = k_2 A - d_2 C$

where:

- $A(t)$ is the **activation level** of an immune-cell population (0 = resting, 1 = fully active).  
- $C(t)$ is the **cytokine concentration** driving activation.  
- $k_1$ is the **activation rate constant**.  
- $K_C$ is the **half-saturation constant**, describing cytokine sensitivity. (Scaled to 1 in this demo.) 
- $d_1$ is the **deactivation rate constant**.  
- $k_2$ is the **cytokine production rate** per unit activation.  
- $d_2$ is the **cytokine decay/clearance rate**.  
