import numpy as np
from pvlib import singlediode as _singlediode
from pvlib.mismatch import (_setup_currents, _singlediode_mismatch,
                            _v_from_i_mismatch, _iv_series,
                            _interpolate_curve, _iv_parallel,
                            _iv_parallel_strings)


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
        [1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5, 5., 5.5], ])
    sunsolve_voltages = np.array(
        [[106.51, 105.10899999999999, 103.554,
          101.76300000000001, 99.56,
          96.376000000000005, 48.706000000000003,
          45.524999999999999, 44.24,
          42.194000000000003], ])
    xyce_voltages = np.array([
        [106.53001420000001, 105.1284256,
         103.57315919999999, 101.7831631,
         99.5802625, 96.3959485,
         48.7152532, 45.5353417,
         44.2505189, 42.2050763], ])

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


def test__iv_series():
    # The series IV curve runs from (0, Isc) to (Voc, 0), is monotonic, and
    # contains the MPP found by _singlediode_mismatch.
    IL = np.array([[6., 6.], [4., 6.]])  # 2 devices, 2 times
    Io, Rs, Rsh, nNsVth = 1e-9, 0.5, 2000., 2.5
    isc, voc, imp, vmp = _singlediode_mismatch(IL, Io, Rs, Rsh, nNsVth,
                                               neg_v_limit=-5.)
    voltages, currents, vmp2, imp2 = _iv_series(IL, Io, Rs, Rsh, nNsVth,
                                                neg_v_limit=-5., npts=50)
    assert voltages.shape == currents.shape == (2, 50)
    np.testing.assert_allclose(vmp2, vmp)
    np.testing.assert_allclose(imp2, imp)
    np.testing.assert_allclose(currents[:, 0], isc)
    np.testing.assert_allclose(voltages[:, 0], 0., atol=1e-6)
    np.testing.assert_allclose(currents[:, -1], 0.)
    np.testing.assert_allclose(voltages[:, -1], voc)
    assert (np.diff(voltages, axis=1) >= 0).all()
    assert (np.diff(currents, axis=1) <= 0).all()
    for k in range(2):
        assert np.any(np.isclose(voltages[k], vmp[k])
                      & np.isclose(currents[k], imp[k]))


def test__interpolate_curve_repeated_voltage():
    # A repeated voltage point (e.g. the MPP inserted on an existing point)
    # must not break the spline. The interpolated curve passes through the
    # input points and is zero above the largest input voltage.
    voltages = np.array([[0., 1., 2., 2., 3.]])
    currents = np.array([[5., 4.9, 4.5, 4.5, 0.]])
    vx = np.array([[0., 0.5, 2., 2.5, 3., 4.]])
    result, _ = _interpolate_curve(vx, voltages, currents)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result[0, [0, 2, 4, 5]], [5., 4.5, 0., 0.],
                               atol=1e-12)


def test__iv_parallel_identical_strings():
    # Two identical IV curves in parallel give twice the current at each
    # voltage. The MPP is at the same voltage as for one curve, with twice
    # the current.
    params = (6., 1e-9, 0.5, 1000., 2.5)  # IL, Io, Rs, Rsh, nNsVth
    _, voc, imp, vmp, *_ = _singlediode._lambertw(*params)
    voltage = np.linspace(0., voc, 200)[np.newaxis, :]
    current = _singlediode._lambertw_i_from_v(voltage, *params)

    voltage_parallel, current_parallel, vmp_parallel, imp_parallel = \
        _iv_parallel([(voltage, current), (voltage, current)], npts=200)

    expected_current = 2 * _singlediode._lambertw_i_from_v(
        voltage_parallel, *params)
    np.testing.assert_allclose(current_parallel, expected_current, atol=1e-4)
    np.testing.assert_allclose(vmp_parallel, vmp, atol=1e-3)
    np.testing.assert_allclose(imp_parallel, 2 * imp, atol=2e-4)


def test__iv_parallel_sums_different_strings():
    # Two different IV curves in parallel: at each voltage the current is
    # the sum of the currents of the two curves, where a curve gives no
    # current above its Voc.
    params0 = (6., 1e-9, 0.5, 1000., 2.5)  # IL, Io, Rs, Rsh, nNsVth
    params1 = (4., 1e-9, 0.5, 1000., 2.5)
    voc0 = _singlediode._lambertw(*params0)[1]
    voc1 = _singlediode._lambertw(*params1)[1]
    voltage0 = np.linspace(0., voc0, 200)[np.newaxis, :]
    voltage1 = np.linspace(0., voc1, 200)[np.newaxis, :]
    current0 = _singlediode._lambertw_i_from_v(voltage0, *params0)
    current1 = _singlediode._lambertw_i_from_v(voltage1, *params1)

    voltage_parallel, current_parallel, _, _ = _iv_parallel(
        [(voltage0, current0), (voltage1, current1)], npts=100)

    current0_expected = _singlediode._lambertw_i_from_v(
        voltage_parallel, *params0)
    current1_expected = _singlediode._lambertw_i_from_v(
        voltage_parallel, *params1)
    current0_expected[voltage_parallel > voc0] = 0.
    current1_expected[voltage_parallel > voc1] = 0.

    np.testing.assert_allclose(
        current_parallel, current0_expected + current1_expected, atol=1e-3)


def test__iv_parallel_current_zero_above_voc():
    # Two IV curves in parallel with different Voc: above the lower Voc,
    # only the curve with the higher Voc contributes current.
    params0 = (4., 1e-9, 0.5, 1000., 2.5)  # IL, Io, Rs, Rsh, nNsVth
    params1 = (6., 1e-9, 0.5, 1000., 2.5)
    voc0 = _singlediode._lambertw(*params0)[1]
    voc1 = _singlediode._lambertw(*params1)[1]
    voltage0 = np.linspace(0., voc0, 200)[np.newaxis, :]
    voltage1 = np.linspace(0., voc1, 200)[np.newaxis, :]
    current0 = _singlediode._lambertw_i_from_v(voltage0, *params0)
    current1 = _singlediode._lambertw_i_from_v(voltage1, *params1)

    voltage_parallel, current_parallel, _, _ = _iv_parallel(
        [(voltage0, current0), (voltage1, current1)], npts=100)

    above_voc0 = voltage_parallel > voc0
    assert above_voc0.any()

    expected_current = _singlediode._lambertw_i_from_v(
        voltage_parallel, *params1)
    expected_current[voltage_parallel > voc1] = 0.
    np.testing.assert_allclose(
        current_parallel[above_voc0], expected_current[above_voc0],
        atol=1e-3)


def test__iv_parallel_strings_one_string():
    # One string in parallel gives the series result: the same Voc, and the
    # same maximum power as _singlediode_mismatch. The parallel MPP comes
    # from a spline through the series curve, so it differs slightly from
    # the series MPP.
    IL = np.array([[6.], [4.]])
    params = (IL, 1e-9, 0.5, 2000., 2.5)
    _, voc, imp, vmp = _singlediode_mismatch(*params, neg_v_limit=-5.)
    for npts, rtol in [(100, 1e-4), (2000, 1e-6)]:
        voltages, currents, vmp2, imp2 = _iv_parallel_strings(
            [params], neg_v_limit=-5., npts=npts)
        np.testing.assert_allclose(voltages[:, -1], voc)
        np.testing.assert_allclose(vmp2 * imp2, vmp * imp, rtol=rtol)


def test__iv_parallel_strings_unequal_string_lengths():
    # Two strings in parallel, one string shorter by 0, 3 or 6 modules. The
    # MPP matches cwhanse/parallel_mismatch, run_cases_v2.py, where the case
    # is set up to compare with Smith et al. (2021), and the parallel power
    # does not exceed the sum of the string powers.
    # Module is JKM270PP-60 at 800 W/m2 and 50 C (calcparams_cec, CEC
    # database, with 2 x 0.013 ohm connector resistance added to R_s), plus
    # 1.4 ohm homerun resistance on the last module of each string.
    il, io, rs, rsh, nNsVth = (7.379186605214, 8.358628940463879e-09,
                               0.30800900000000003, 332.1429825,
                               1.7040523768237466)
    expected = {0: (330.02534731203605, 13.640902664361585),
                3: (258.9959009423125, 13.574715774643785),
                6: (170.81455383713114, 13.529743582203029)}
    for missing, (vmp_exp, imp_exp) in expected.items():
        strings = []
        for nmodules in (12, 12 - missing):
            rs_string = np.full((nmodules, 1), rs)
            rs_string[-1] += 1.4  # homerun resistance
            strings.append((np.full((nmodules, 1), il), io, rs_string, rsh,
                            nNsVth))
        voltages, currents, vmp, imp = _iv_parallel_strings(
            strings, neg_v_limit=-1., npts=5000)
        assert voltages.shape == currents.shape == (1, 5000)
        np.testing.assert_allclose(vmp * imp, vmp_exp * imp_exp, rtol=1e-6)
        np.testing.assert_allclose(vmp, vmp_exp, atol=1e-3)
        np.testing.assert_allclose(imp, imp_exp, atol=1e-4)
        # parallel power can't exceed the sum of the string powers (allowing
        # for the small spline error, see the one-string test)
        pmp_strings = sum(v * i for _, _, v, i in
                          (_iv_series(*s, neg_v_limit=-1., npts=5000)
                           for s in strings))
        assert vmp[0] * imp[0] <= pmp_strings[0] * (1 + 1e-6)
