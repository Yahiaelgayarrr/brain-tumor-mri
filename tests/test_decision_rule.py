"""D-011 decision rule vs plain argmax."""
import numpy as np

from btmri.eval.metrics import decide_argmax, decide_threshold

PROBS = np.array([[0.30, 0.20, 0.05, 0.45],      # argmax = no, but P(tumor) = 0.55
                  [0.10, 0.10, 0.10, 0.70],      # P(tumor) = 0.30
                  [0.05, 0.05, 0.80, 0.10]])


def test_threshold_vs_argmax():
    assert decide_argmax(PROBS).tolist() == [3, 3, 2]
    assert decide_threshold(PROBS, 0.5, no_idx=3).tolist() == [0, 3, 2]     # row 0 flips to the best tumor type (gl)
    assert decide_threshold(PROBS, 0.6, no_idx=3).tolist() == [3, 3, 2]
    assert decide_threshold(PROBS, 0.2, no_idx=3).tolist() == [0, 0, 2]


def test_threshold_is_inclusive():
    p = np.array([[0.5, 0.0, 0.0, 0.5]])
    assert decide_threshold(p, 0.5, no_idx=3).tolist() == [0]


def test_no_index_is_not_hard_coded():
    p = np.array([[0.45, 0.30, 0.20, 0.05]])     # class 0 is "no" here
    assert decide_threshold(p, 0.5, no_idx=0).tolist() == [1]
