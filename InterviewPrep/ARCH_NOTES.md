# 🧱 Architecture & SOLID Cheat Sheet

## ✅ SOLID Principles

| Letter | Name                                | Core Idea                                                                      | Pythonic Example                                                                                     |
| :----- | :---------------------------------- | :----------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------- |
| **S**  | **Single Responsibility Principle** | A class or function should have *one reason to change* — one coherent purpose. | Keep `fit_parameters()` (model fitting) separate from `plot_combined_fan()` (visualization).         |
| **O**  | **Open/Closed Principle**           | Code should be *open for extension* but *closed for modification*.             | Add a new solver via an injected callable, not by editing `ode_system()`.                            |
| **L**  | **Liskov Substitution Principle**   | Subtypes must be usable wherever their base type is expected — same contract.  | Any `Fitter` with a `.fit(data)` method can replace another.                                         |
| **I**  | **Interface Segregation Principle** | Prefer *many small* interfaces to one large, general one.                      | Split plotting into `plot_activation()` / `plot_cytokine()` instead of a single monolithic `plot()`. |
| **D**  | **Dependency Inversion Principle**  | High-level modules depend on *abstractions*, not *concrete implementations*.   | `perform_cohort_study()` depends on a `Fitter` interface, not directly on SciPy.                     |

---

## Core Architectural Principles

| Principle                  | Essence                                                         | Example / Heuristic                                        |
| :------------------------- | :-------------------------------------------------------------- | :--------------------------------------------------------- |
| **Separation of Concerns** | Each layer (domain, app, presentation) handles a distinct role. | Keep ODE math separate from plotting or I/O.               |
| **Encapsulation**          | Hide implementation details; expose minimal stable APIs.        | Only export public names in `__all__`.                     |
| **Abstraction**            | Represent *what* not *how*; think in terms of concepts.         | Use `ModelSpec` or `SimulationData` objects instead of raw |