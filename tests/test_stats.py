from defgate import stats as st


def test_holm_step_down_is_monotone():
    adj = st.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5})
    assert adj == {"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5}


def test_pooled_rate_weights_items_by_cells():
    assert st.pooled([(1.0, 1), (0.0, 3)]) == 0.25


def test_bootstrap_ci_brackets_estimate_and_p_direction():
    vals = [-0.2] * 40 + [0.0] * 10
    est, (lo, hi), boots = st.bootstrap(vals, st.mean, b=2000)
    assert lo <= est <= hi < 0
    assert st.p_less(boots, 0.0) < 0.001 and st.p_greater(boots, 0.0) > 0.99


def test_mcnemar_exact():
    assert st.mcnemar_exact(0, 0) == 1.0
    assert abs(st.mcnemar_exact(0, 6) - 2 / 64) < 1e-12
