import numpy as np

from nlos.preprocessing.contract import (
    InputContract,
    build_inputs,
    detect_first_path,
    extract_windows,
    noise_std,
)


def synthetic_cir(first_path: int, n_taps: int = 400, noise: float = 1.0, seed: int = 0):
    """Gaussian noise floor, a first-path pulse and a stronger reflection 5 taps later."""
    rng = np.random.default_rng(seed)
    cir = np.abs(rng.normal(0, noise, n_taps)).astype(np.float32)
    cir[first_path] += 40.0
    cir[first_path + 5] += 80.0
    return cir


def test_detector_finds_the_first_path_before_a_stronger_reflection():
    cir = np.stack([synthetic_cir(fp, seed=fp) for fp in (150, 200, 260)])
    assert detect_first_path(cir).tolist() == [150, 200, 260]


def test_window_starts_pre_taps_before_the_first_path():
    contract = InputContract(pre_taps=10, post_taps=20)
    cir = np.arange(100, dtype=np.float32)[None]
    window = extract_windows(cir, np.array([50]), contract)
    assert window.shape == (1, 30)
    assert window[0, 0] == 40 and window[0, 10] == 50 and window[0, -1] == 69


def test_window_is_zero_padded_at_the_edges():
    contract = InputContract(pre_taps=10, post_taps=20)
    cir = np.ones((1, 25), dtype=np.float32)
    window = extract_windows(cir, np.array([5]), contract)
    assert window[0, :5].sum() == 0 and window[0, 5:30].sum() == 25


def test_noise_std_uses_the_taps_before_the_window():
    cir = np.zeros((1, 300), dtype=np.float32)
    cir[0, :100:2] = 2.0  # alternating 2/0 before the window: std = 1
    cir[0, 200:] = 1000.0  # signal far after the window start must not count
    assert np.isclose(noise_std(cir, np.array([110]))[0], 1.0)


def test_inputs_are_scaled_by_the_noise_floor():
    contract = InputContract()
    cir = synthetic_cir(200, noise=2.0)[None]
    x, first_path = build_inputs(cir, contract)
    sigma = noise_std(cir, first_path, contract)[0]
    raw = extract_windows(cir, first_path, contract)
    assert x.shape == (1, contract.length)
    assert np.allclose(x, raw / (contract.noise_scale * sigma))
