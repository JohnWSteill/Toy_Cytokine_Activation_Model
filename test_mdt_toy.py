import mdt_toy


def test_create_synthetic_data():
    data = mdt_toy.create_synthetic_data(
        A_0=0.2,
        C_0=0.4,
        k1=0.3,
        k2=0.5,
        dt=0.1,
        noise_level=0.05,
        num_samples=100,
    )
    assert data.shape == (100, 3)
    assert all(col in data.columns for col in ["time", "A", "C"])
    assert data.isnull().sum().sum() == 0


def test_fit_parameters():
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
