import numpy as np
import mdt_toy


def test_create_synthetic_data() -> None:
    data = mdt_toy.create_synthetic_data(
        A_0=0.2,
        C_0=0.4,
        k1=0.3,
        k2=0.5,
        dt=0.1,
        noise_level=0.05,
        num_samples=100,
    )
    assert len(data) == 100
    assert isinstance(data, mdt_toy.SimulationData)
    assert len(data.t) == len(data.A) == len(data.C) == 100
    assert data.meta is not None
    assert data.meta["k1"] == 0.3
    assert data.meta["k2"] == 0.5


def test_fit_parameters() -> None:
    # True patient-specific parameters
    k1_truth = 0.3
    k2_truth = 0.5

    # Population constants (same as defaults)
    d1 = mdt_toy.D1_POPULATION
    d2 = mdt_toy.D2_POPULATION

    data = mdt_toy.create_synthetic_data(
        A_0=0.2,
        C_0=0.4,
        k1=k1_truth,
        k2=k2_truth,
        d1=d1,
        d2=d2,
        dt=0.1,
        noise_level=0.05,
        num_samples=100,
    )

    (k1_fit, k2_fit) = mdt_toy.fit_parameters(data, d1=d1, d2=d2)

    # Check that fitted parameters are close to truth
    assert (
        abs(k1_fit - k1_truth) < 0.1
    ), f"k1: expected {k1_truth}, got {k1_fit}"
    assert (
        abs(k2_fit - k2_truth) < 0.1
    ), f"k2: expected {k2_truth}, got {k2_fit}"


def test_simulation_data_properties() -> None:
    """Test SimulationData properties and metadata handling."""
    # Create simulation data
    sim_data = mdt_toy.create_synthetic_data(
        k1=0.3, k2=0.5, num_samples=50, random_seed=42
    )

    # Test basic properties
    assert len(sim_data) == 50
    assert isinstance(sim_data, mdt_toy.SimulationData)
    assert len(sim_data.t) == len(sim_data.A) == len(sim_data.C) == 50

    # Test metadata
    assert sim_data.meta is not None
    assert sim_data.meta["k1"] == 0.3
    assert sim_data.meta["k2"] == 0.5
    assert sim_data.meta["d1"] == mdt_toy.D1_POPULATION
    assert sim_data.meta["d2"] == mdt_toy.D2_POPULATION

    # Test arrays are numpy arrays
    assert isinstance(sim_data.t, np.ndarray)
    assert isinstance(sim_data.A, np.ndarray)
    assert isinstance(sim_data.C, np.ndarray)
