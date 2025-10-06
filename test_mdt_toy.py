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
