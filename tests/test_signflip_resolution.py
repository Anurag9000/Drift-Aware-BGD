import pytest
from drift_aware_bgd.signflip_resolution import signflip_resolution, min_two_sided_signflip_p


def test_five_seed_exact_signflip_p_floor_precludes_nominal_005():
    report=signflip_resolution(5,30)
    assert report['minimal_two_sided_exact_p']==.0625
    assert not report['nominal_significance_possible']
    assert not report['holm_any_rejection_possible']
    assert report['minimum_pairs_nominal']==6
    assert report['minimum_pairs_first_holm']==11


def test_hypothesis_count_must_exclude_replicate_seeds():
    # 4 methods x 5 seeds x 3 severities x 5 rates = 300 runs.
    # Two-method comparisons yield 3x5x2=30 statistical hypotheses.
    report=signflip_resolution(11,3*5*2)
    assert report['hypothesis_family_size']==30
    assert report['minimal_first_holm_adjusted_p']==pytest.approx(30/1024)
    assert report['holm_any_rejection_possible']
    assert not signflip_resolution(10,30)['holm_any_rejection_possible']


def test_stricter_large_family_requires_13_seeds():
    assert signflip_resolution(5,150)['minimum_pairs_first_holm']==13


def test_single_pair_cannot_reject_sharp_symmetry_null():
    assert min_two_sided_signflip_p(1)==1


def test_hypothesis_family_and_inputs_must_be_valid():
    for args in [(0,30),(5,0),(-1,5),(True,5),(5,True)]:
        with pytest.raises(ValueError):signflip_resolution(*args)
    for alpha in (0,1,float('nan'),float('inf'),-1,True):
        with pytest.raises(ValueError):signflip_resolution(5,30,alpha=alpha)


def test_monte_carlo_add_one_resolution_is_reported_separately():
    r=signflip_resolution(5,30,mc_iterations=999)
    assert r['smallest_mc_add_one_p']==.001
    assert r['minimal_two_sided_exact_p']==.0625
