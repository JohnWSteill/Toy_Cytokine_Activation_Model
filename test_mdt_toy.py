import mdt_toy


def test_create_synthetic_data():
    data = mdt_toy.create_synthetic_data(
        A_0=0.2,
        C_0=0.4,
        k1=0.3,
        d1=0.2,
        k2=0.5,
        d2=0.1,
        dt=0.1,
        noise_level=0.05,
        num_samples=100,
    )
    assert data.shape == (100, 3)
    assert all(col in data.columns for col in ["time", "A", "C"])
    assert data.isnull().sum().sum() == 0


def test_fit_parameters():
    k1_truth = 0.3
    d1_truth = 0.2
    k2_truth = 0.5
    d2_truth = 0.1

    data = mdt_toy.create_synthetic_data(
        A_0=0.2,
        C_0=0.4,
        k1=k1_truth,
        d1=d1_truth,
        k2=k2_truth,
        d2=d2_truth,
        dt=0.1,
        noise_level=0.05,
        num_samples=200,
    )

    (k1_fit, d1_fit, k2_fit, d2_fit) = mdt_toy.fit_parameters(data)

    err_2_norm = (
        (k1_fit - k1_truth) ** 2
        + (d1_fit - d1_truth) ** 2
        + (k2_fit - k2_truth) ** 2
        + (d2_fit - d2_truth) ** 2
    ) ** 0.5

    assert err_2_norm < 0.4
