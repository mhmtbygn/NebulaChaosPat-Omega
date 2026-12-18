"""Statistical tests against the worked examples of NIST SP 800-22 Rev. 1a."""
import numpy as np
import randomness_analysis as ra

EPS100 = np.array([int(c) for c in '1100100100001111110110101010001000100001011010001100001000110100110001001100011001100010100010111000'], np.uint8)


def test_sp800_22_examples():
    assert abs(ra.monobit(EPS100) - 0.109599) < 1e-6
    assert abs(ra.block_frequency(EPS100, 10) - 0.706438) < 1e-6
    assert abs(ra.runs(EPS100) - 0.500798) < 1e-6
    assert abs(ra.approximate_entropy(EPS100, 2) - 0.235301) < 1e-6
    assert abs(ra.dft(EPS100) - 0.646355) < 1e-6
    assert abs(ra.runs(np.array([1, 0, 0, 1, 1, 0, 1, 0, 1, 1], np.uint8)) - 0.147232) < 1e-6
    assert abs(ra.approximate_entropy(np.array([0, 1, 0, 0, 1, 1, 0, 1, 0, 1], np.uint8), 3) - 0.261961) < 1e-6


def test_estimators_on_known_streams():
    rng = np.random.default_rng(0); b = rng.integers(0, 2, 200000).astype(np.uint8)
    assert ra.mcv_min_entropy(b) > 0.97 and ra.markov_min_entropy(b) > 0.97 and ra.mutual_information(b) < 1e-4
    sticky = np.repeat(b[:20000], 10)
    assert ra.markov_min_entropy(sticky) < 0.2 and ra.serial_corr(sticky) > 0.85
    assert ra.battery(ra.sha_counter_bits(200000))['tests_passed_of_6'] >= 5
