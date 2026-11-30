import numpy as np
from pvlib import singlediode as _singlediode
from pvlib.mismatch import (_setup_currents, _singlediode_mismatch,
                            _v_from_i_mismatch)


def test__setup_currents():

    # 2 devices, 1 time
    cur_bkpts = np.array([[4.1, 5.2]]).T
    string_isc = np.array([6.])
    curs = _setup_currents(cur_bkpts, string_isc, 10)
    assert np.isin(cur_bkpts, curs).all()
    assert (np.diff(curs) < 0.).all()  # strictly decreasing
    assert curs[:, -1] == 0.
    assert curs[:, 0] == string_isc


def test__singlediode_mismatch_isc_voc():

    # 2 devices, 1 time
    # Isc should be equal to the current on the higher curve where voltage is
    # +neg_v_limit
    # Voc should be equal to the sum of Voc from each device
    IL = np.array([[1.0], [6.01]])
    Io = 1e-9
    nNsVth = 2.5
    Rs = 0.5
    Rsh = 1000.
    neg_v_limit = -5.
    expected_isc = _singlediode._lambertw_i_from_v(
        -neg_v_limit, IL[1], Io, Rs, Rsh, nNsVth)
    expected_voc = _singlediode._lambertw_v_from_i(
        0, IL, Io, Rs, Rsh, nNsVth)
    isc, voc, _, _ = _singlediode_mismatch(
        IL, Io, Rs, Rsh, nNsVth, neg_v_limit=neg_v_limit)
    assert np.isclose(isc[0], expected_isc)
    assert np.isclose(voc[0], expected_voc.sum())


def test__singlediode_mismatch_five_points():
    # Expected values from SunSolve (K. McIntosh, private communcication,
    # Sept. 2026). pvlib calculations are corroborated by comparison with
    # the SunSolve calculations.
    IL = np.array([[6.], [4.]])
    Io = np.array([[1e-9], [5e-8]])
    Rs = np.array([[0.5], [0.7]])
    Rsh = np.array([[2000.], [1200.]])
    nNsVth = np.array([[2.5], [2.9]])
    neg_v_limit = -5.

    expected = {
        'isc': np.array([5.9960000000000004]),
        'voc': np.array([109.01309999999999]),
        'imp': np.array([3.8311999999999999]),
        'vmp': np.array([92.014600000000002]),
        'pmp': np.array([352.52499999999998]),
        'ff': np.array([0.53932586979593367]),
    }

    isc, voc, imp, vmp = _singlediode_mismatch(
        IL, Io, Rs, Rsh, nNsVth, neg_v_limit=neg_v_limit)
    pmp = imp * vmp
    ff = pmp / (isc * voc)

    np.testing.assert_allclose(isc, expected['isc'], atol=1e-3, rtol=0.)
    np.testing.assert_allclose(voc, expected['voc'], atol=5e-3, rtol=0.)
    np.testing.assert_allclose(imp, expected['imp'], atol=2e-3, rtol=0.)
    np.testing.assert_allclose(vmp, expected['vmp'], atol=5e-2, rtol=0.)
    np.testing.assert_allclose(pmp, expected['pmp'], atol=2e-2, rtol=0.)
    np.testing.assert_allclose(ff, expected['ff'], atol=1e-5, rtol=0.)


def test__v_from_i_mismatch_corroboration():
    # Expected values from SunSolve (K. McIntosh, private communication,
    # Sept. 2026) and from Xyce (N. Jost, private communication, Sept. 2026).
    IL = np.array([[6.], [4.]])
    Io = np.array([[1e-9], [5e-8]])
    Rs = np.array([[0.5], [0.7]])
    Rsh = np.array([[2000.], [1200.]])
    nNsVth = np.array([[2.5], [2.9]])
    neg_v_limit = -5.

    # currents and voltages one row per device
    currents = np.array([
        [1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5, 5., 5.5],
        ])
    sunsolve_voltages = np.array([
        [106.51, 105.10899999999999, 103.554,
         101.76300000000001, 99.56,
         96.376000000000005, 48.706000000000003,
         45.524999999999999, 44.24,
         42.194000000000003],
        ])
    xyce_voltages = np.array([
        [106.53001420000001, 105.1284256,
         103.57315919999999, 101.7831631,
         99.5802625, 96.3959485,
         48.7152532, 45.5353417,
         44.2505189, 42.2050763],
        ])

    voltages = _v_from_i_mismatch(
        currents, IL, Io, Rs, Rsh, nNsVth, neg_v_limit=neg_v_limit)

    np.testing.assert_allclose(voltages, sunsolve_voltages, atol=5e-3)
    np.testing.assert_allclose(voltages, xyce_voltages, atol=2e-2)


def test__v_from_i_mismatch_single_curve():
    # One IV curve in should give the same IV curve out. Use parameters from
    # the SunSolve/Xyce comparison and evaluate many voltage points by first
    # choosing 50 current points.
    IL = np.array([[6.]])
    Io = np.array([[1e-9]])
    Rs = np.array([[0.5]])
    Rsh = np.array([[2000.]])
    nNsVth = np.array([[2.5]])
    neg_v_limit = -5.
    currents = np.linspace(0., 5.5, 50)[np.newaxis, :]

    expected = _singlediode._lambertw_v_from_i(
        currents, IL, Io, Rs, Rsh, nNsVth)
    voltages = _v_from_i_mismatch(
        currents, IL, Io, Rs, Rsh, nNsVth, neg_v_limit=neg_v_limit)

    np.testing.assert_allclose(voltages, expected)


def test__v_from_i_mismatch_identical_curves_in_series():
    # Two identical IV curves in series should have the same current and the
    # sum of the voltages from the two curves.
    IL = np.array([[6.], [6.]])
    Io = np.array([[1e-9], [1e-9]])
    Rs = np.array([[0.5], [0.5]])
    Rsh = np.array([[2000.], [2000.]])
    nNsVth = np.array([[2.5], [2.5]])
    neg_v_limit = -5.
    currents = np.linspace(0., 5.5, 50)[np.newaxis, :]

    expected_single = _singlediode._lambertw_v_from_i(
        currents, IL[:1], Io[:1], Rs[:1], Rsh[:1], nNsVth[:1])
    voltages = _v_from_i_mismatch(
        currents, IL, Io, Rs, Rsh, nNsVth, neg_v_limit=neg_v_limit)

    np.testing.assert_allclose(voltages, 2 * expected_single)
