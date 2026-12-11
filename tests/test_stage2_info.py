import math

from emergent.analysis.descriptive import words
from emergent.analysis.stage2_info import H_MIN, alice_windows, rarefied_entropy, zipf_slope


def test_h_min_is_log2_of_candidates():
    assert math.isclose(H_MIN, math.log2(40))


def test_rarefied_entropy_uses_fixed_sample_size():
    uniform = [[i % 8] for i in range(800)]
    mean, lo, hi = rarefied_entropy(uniform, 400, draws=20)
    assert 2.9 < lo <= mean <= hi < 3.1
    assert all(math.isnan(v) for v in rarefied_entropy([[1, 2]], 400, draws=5))


def test_alice_windows_match_word_lengths():
    raw = ("Alice was beginning to get very tired of sitting by her sister on the bank " * 50).split()
    lengths = [1, 3, 7, 12]
    windows = alice_windows(raw, lengths, seed=0)
    assert [len(words(w)) for w in windows] == lengths


def test_zipf_slope_of_ideal_zipf_is_minus_one():
    seqs = [[f"w{r}"] * round(1000 / r) for r in range(1, 60)]
    assert abs(zipf_slope(seqs) + 1) < 0.05
