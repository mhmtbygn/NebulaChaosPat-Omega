"""The SP 800-22 implementation against worked examples of NIST SP 800-22 Rev. 1a (section numbers in comments)."""
import numpy as np
import nist_sp800_22 as ns

B = lambda s: np.array([int(c) for c in s], np.uint8)
EPS100 = B('1100100100001111110110101010001000100001011010001100001000110100110001001100011001100010100010111000')


def test_frequency_block_runs_dft_apen():
    assert abs(ns.frequency(EPS100) - 0.109599) < 1e-6                       # 2.1.8
    assert abs(ns.block_frequency(EPS100, 10) - 0.706438) < 1e-6             # 2.2.8
    assert abs(ns.runs(EPS100) - 0.500798) < 1e-6                            # 2.3.8
    assert abs(ns.dft(EPS100) - 0.646355) < 1e-6                             # 2.6.8
    assert abs(ns.approximate_entropy(EPS100, 2) - 0.235301) < 1e-6          # 2.12.8


def test_cumulative_sums():
    f, r = ns.cumulative_sums(EPS100)                                        # 2.13.8
    assert abs(f - 0.219194) < 1e-6 and abs(r - 0.114866) < 1e-6


def test_longest_run():
    e = B('11001100000101010110110001001100111000000000001001001101010100010001001111010110100000001101011111001100111001101101100010110010')
    assert abs(ns.longest_run(e) - 0.180609) < 2e-5                          # 2.4.8


def test_rank():
    assert abs(ns.rank(B('01011001001010101101'), 3) - 0.741948) < 1e-6      # 2.5.4


def test_non_overlapping_template():
    p = ns.non_overlapping_template(B('10100100101110010110'), m=3, N=2, templates=[0b001])
    assert abs(float(p[0]) - 0.344154) < 1e-6                                # 2.7.4
    assert len(ns.aperiodic_templates(9)) == 148


def test_universal_statistic():
    fn, K = ns.universal_statistic(B('01011010011101010111'), 2, 4)          # 2.9.4
    assert K == 6 and abs(fn - 1.1949875) < 1e-7


def test_linear_complexity_of_a_block():
    assert int(ns.berlekamp_massey(B('1101011110001')[None, :])[0]) == 4     # 2.10.4


def test_serial():
    p1, p2 = ns.serial(B('0011011101'), 3)                                   # 2.11.4
    assert abs(p1 - 0.808792) < 1e-6 and abs(p2 - 0.670320) < 1e-6


def test_random_excursions():
    e = B('0110110101')                                                      # 2.14.4 and 2.15.4
    # the standard evaluates this example with class probabilities rounded to four digits (P = 0.502529);
    # exact probabilities give 0.502488
    assert abs(ns.random_excursions(e, min_cycles=0)[4] - 0.502529) < 1e-4
    assert abs(ns.random_excursions_variant(e, min_cycles=0)[9] - 0.683091) < 1e-6


def test_reference_generator_is_not_rejected():
    e = np.random.default_rng(7).integers(0, 2, 1_000_000).astype(np.uint8); r = ns.all_tests(e)
    flat = [p for v in r.values() if v is not None for p in v]
    assert len(flat) >= 162 and np.mean(np.array(flat) >= 0.01) > 0.95 and min(flat) > 1e-6
