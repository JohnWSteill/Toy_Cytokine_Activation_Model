# Minimal Mechanistic Modeling Interview Exercise

Brief: Create a demo that explores concepts in creating a Medical Digital Twin (MDT).

## Plan

I would like to explore coding up a minimal Activation/Cytokine feedback model: 
* Specify a toy ODE model
* Implement with Scipy
* Fit to synthetic data
* Run a virtual cohort with parameter variability
* Plot results with Matplotlib

## Model

The toy immune-activation model consists of two coupled ordinary differential equations:

$$
\frac{dA}{dt} = k_1 \, \frac{C}{K_C + C} - d_1 A
$$

$$
\frac{dC}{dt} = k_2 A - d_2 C
$$

where:

- \(A(t)\) is the **activation level** of an immune-cell population (0 = resting, 1 = fully active).  
- \(C(t)\) is the **cytokine concentration** driving activation.  
- \(k_1\) is the **maximum activation rate constant**.  
- \(K_C\) is the **half-saturation constant**, describing cytokine sensitivity.  
- \(d_1\) is the **deactivation rate constant**.  
- \(k_2\) is the **cytokine production rate** per unit activation.  
- \(d_2\) is the **cytokine decay/clearance rate**.  