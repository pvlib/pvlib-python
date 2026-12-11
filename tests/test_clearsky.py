import numpy as np
from numpy import nan
import pandas as pd
import zoneinfo
from scipy.linalg import hankel

import pytest
from numpy.testing import assert_allclose
from .conftest import assert_frame_equal, assert_series_equal

from pvlib.location import Location
from pvlib import clearsky
from pvlib import solarposition
from pvlib import atmosphere
from pvlib import irradiance

from .conftest import TESTS_DATA_DIR


def test_ineichen_series():
    times = pd.date_range(start='2014-06-24', end='2014-06-25', freq='3h',
                          tz='America/Phoenix')
    apparent_zenith = pd.Series(np.array(
        [124.0390863, 113.38779941, 82.85457044, 46.0467599, 10.56413562,
         34.86074109, 72.41687122, 105.69538659, 124.05614124]),
        index=times)
    am = pd.Series(np.array(
        [nan, nan, 6.97935524, 1.32355476, 0.93527685,
         1.12008114, 3.01614096, nan, nan]),
        index=times)
    expected = pd.DataFrame(np.
        array([[   0.        ,    0.        ,    0.        ],
               [   0.        ,    0.        ,    0.        ],
               [  65.49426624,  321.16092181,   25.54562017],
               [ 704.6968125 ,  888.90147035,   87.73601277],
               [1044.1230677 ,  953.24925854,  107.03109696],
               [ 853.02065704,  922.06124712,   96.42909484],
               [ 251.99427693,  655.44925241,   53.9901349 ],
               [   0.        ,    0.        ,    0.        ],
               [   0.        ,    0.        ,    0.        ]]),
                            columns=['ghi', 'dni', 'dhi'],
                            index=times)

    out = clearsky.ineichen(apparent_zenith, am, 3)
    assert_frame_equal(expected, out)


def test_ineichen_series_perez_enhancement():
    times = pd.date_range(start='2014-06-24', end='2014-06-25', freq='3h',
                          tz='America/Phoenix')
    apparent_zenith = pd.Series(np.array(
        [124.0390863, 113.38779941, 82.85457044, 46.0467599, 10.56413562,
         34.86074109, 72.41687122, 105.69538659, 124.05614124]),
        index=times)
    am = pd.Series(np.array(
        [nan, nan, 6.97935524, 1.32355476, 0.93527685,
         1.12008114, 3.01614096, nan, nan]),
        index=times)
    expected = pd.DataFrame(np.
        array([[   0.        ,    0.        ,    0.        ],
               [   0.        ,    0.        ,    0.        ],
               [  91.1249279 ,  321.16092171,   51.17628184],
               [ 716.46580547,  888.9014706 ,   99.50500553],
               [1053.42066073,  953.24925905,  116.3286895 ],
               [ 863.54692748,  922.06124652,  106.9553658 ],
               [ 271.06382275,  655.44925213,   73.05968076],
               [   0.        ,    0.        ,    0.        ],
               [   0.        ,    0.        ,    0.        ]]),
                            columns=['ghi', 'dni', 'dhi'],
                            index=times)

    out = clearsky.ineichen(apparent_zenith, am, 3, perez_enhancement=True)
    assert_frame_equal(expected, out)


def test_ineichen_scalar_input():
    expected = {}
    expected['ghi'] = 1038.159219
    expected['dni'] = 942.2081860378344
    expected['dhi'] = 110.26529293612793

    out = clearsky.ineichen(10., 1., 3.)
    for k, v in expected.items():
        assert_allclose(expected[k], out[k])


def test_ineichen_nans():
    length = 4

    apparent_zenith = np.full(length, 10.)
    apparent_zenith[0] = np.nan

    linke_turbidity = np.full(length, 3.)
    linke_turbidity[1] = np.nan

    dni_extra = np.full(length, 1370.)
    dni_extra[2] = np.nan

    airmass_absolute = np.full(length, 1.)

    expected = {}
    expected['ghi'] = np.full(length, np.nan)
    expected['dni'] = np.full(length, np.nan)
    expected['dhi'] = np.full(length, np.nan)

    expected['ghi'][length-1] = 1042.72590228
    expected['dni'][length-1] = 946.35279683
    expected['dhi'][length-1] = 110.75033088

    out = clearsky.ineichen(apparent_zenith, airmass_absolute,
                            linke_turbidity, dni_extra=dni_extra)

    for k, v in expected.items():
        assert_allclose(expected[k], out[k])


def test_ineichen_arrays():
    expected = {}

    expected['ghi'] = (np.
        array([[[1095.77074798, 1054.17449885, 1014.15727338],
                [ 839.40909243,  807.54451692,  776.88954373],
                [ 190.27859353,  183.05548067,  176.10656239]],

               [[ 773.49041181,  625.19479557,  505.33080493],
                [ 592.52803177,  478.92699901,  387.10585505],
                [ 134.31520045,  108.56393694,   87.74977339]],

               [[ 545.9968869 ,  370.78162375,  251.79449885],
                [ 418.25788117,  284.03520249,  192.88577665],
                [  94.81136442,   64.38555328,   43.72365587]]]))

    expected['dni'] = (np.
        array([[[1014.38807396,  942.20818604,  861.11344424],
                [1014.38807396,  942.20818604,  861.11344424],
                [1014.38807396,  942.20818604,  861.11344424]],

               [[ 687.61305142,  419.14891162,  255.50098235],
                [ 687.61305142,  419.14891162,  255.50098235],
                [ 687.61305142,  419.14891162,  255.50098235]],

               [[ 458.62196014,  186.46177428,   75.80970012],
                [ 458.62196014,  186.46177428,   75.80970012],
                [ 458.62196014,  186.46177428,   75.80970012]]]))

    expected['dhi'] = (np.
        array([[[ 81.38267402, 111.96631281, 153.04382915],
                [ 62.3427452 ,  85.77117175, 117.23837487],
                [ 14.13195304,  19.44274618,  26.57578203]],

               [[ 85.87736039, 206.04588395, 249.82982258],
                [ 65.78587472, 157.84030442, 191.38074731],
                [ 14.91244713,  35.77949226,  43.38249342]],

               [[ 87.37492676, 184.31984947, 175.98479873],
                [ 66.93307711, 141.19719644, 134.81217714],
                [ 15.17249681,  32.00680597,  30.5594396 ]]]))

    apparent_zenith = np.linspace(0, 80, 3)
    airmass_absolute = np.linspace(1, 10, 3)
    linke_turbidity = np.linspace(2, 4, 3)

    apparent_zenith, airmass_absolute, linke_turbidity = \
        np.meshgrid(apparent_zenith, airmass_absolute, linke_turbidity)

    out = clearsky.ineichen(apparent_zenith, airmass_absolute, linke_turbidity)

    for k, v in expected.items():
        assert_allclose(expected[k], out[k])


def test_ineichen_dni_extra():
    expected = pd.DataFrame(
        np.array([[1042.72590228,  946.35279683,  110.75033088]]),
        columns=['ghi', 'dni', 'dhi'])

    out = clearsky.ineichen(10, 1, 3, dni_extra=pd.Series(1370))
    assert_frame_equal(expected, out)


def test_ineichen_altitude():
    expected = pd.DataFrame(
        np.array([[1134.24312405,  994.95377835,  154.40492924]]),
        columns=['ghi', 'dni', 'dhi'])

    out = clearsky.ineichen(10, 1, 3, altitude=pd.Series(2000))
    assert_frame_equal(expected, out)


def test_lookup_linke_turbidity():
    times = pd.date_range(start='2014-06-24', end='2014-06-25',
                          freq='12h', tz='America/Phoenix')
    # expect same value on 2014-06-24 0000 and 1200, and
    # diff value on 2014-06-25
    expected = pd.Series(
        np.array([3.11803278689, 3.11803278689, 3.13114754098]), index=times
    )
    out = clearsky.lookup_linke_turbidity(times, 32.125, -110.875)
    assert_series_equal(expected, out)


def test_lookup_linke_turbidity_leapyear():
    times = pd.date_range(start='2016-06-24', end='2016-06-25',
                          freq='12h', tz='America/Phoenix')
    # expect same value on 2016-06-24 0000 and 1200, and
    # diff value on 2016-06-25
    expected = pd.Series(
        np.array([3.11803278689, 3.11803278689, 3.13114754098]), index=times
    )
    out = clearsky.lookup_linke_turbidity(times, 32.125, -110.875)
    assert_series_equal(expected, out)


def test_lookup_linke_turbidity_nointerp():
    times = pd.date_range(start='2014-06-24', end='2014-06-25',
                          freq='12h', tz='America/Phoenix')
    # expect same value for all days
    expected = pd.Series(np.array([3., 3., 3.]), index=times)
    out = clearsky.lookup_linke_turbidity(times, 32.125, -110.875,
                                          interp_turbidity=False)
    assert_series_equal(expected, out)


def test_lookup_linke_turbidity_months():
    times = pd.date_range(start='2014-05-01', end='2014-07-01',
                          freq='1MS', tz='America/Phoenix',
                          ) - pd.Timedelta(days=1)
    expected = pd.Series(
        np.array([2.89918032787, 2.97540983607, 3.19672131148]), index=times
    )
    out = clearsky.lookup_linke_turbidity(times, 32.125, -110.875)
    assert_series_equal(expected, out)


def test_lookup_linke_turbidity_months_leapyear():
    times = pd.date_range(start='2016-05-01', end='2016-07-01',
                          freq='1MS', tz='America/Phoenix',
                          ) - pd.Timedelta(days=1)
    expected = pd.Series(
        np.array([2.89918032787, 2.97540983607, 3.19672131148]), index=times
    )
    out = clearsky.lookup_linke_turbidity(times, 32.125, -110.875)
    assert_series_equal(expected, out)


def test_lookup_linke_turbidity_nointerp_months():
    times = pd.date_range(start='2014-04-10', end='2014-07-10',
                          freq='1MS', tz='America/Phoenix',
                          ) - pd.Timedelta(days=1)
    expected = pd.Series(np.array([2.85, 2.95, 3.]), index=times)
    out = clearsky.lookup_linke_turbidity(times, 32.125, -110.875,
                                          interp_turbidity=False)
    assert_series_equal(expected, out)
    # changing the dates shouldn't matter if interp=False
    times = pd.date_range(start='2014-04-05', end='2014-07-05',
                          freq='1MS', tz='America/Phoenix',
                          ) - pd.Timedelta(days=1)
    out = clearsky.lookup_linke_turbidity(times, 32.125, -110.875,
                                          interp_turbidity=False)
    assert_series_equal(expected, out)


def test_haurwitz():
    apparent_solar_elevation = np.array([-20, -0.05, -0.001, 5, 10, 30, 50, 90])
    apparent_solar_zenith = 90 - apparent_solar_elevation
    data_in = pd.DataFrame(data=apparent_solar_zenith,
                           index=apparent_solar_zenith,
                           columns=['apparent_zenith'])
    expected = pd.DataFrame(np.array([0.,
                                      0.,
                                      0.,
                                      48.6298687941956,
                                      135.741748091813,
                                      487.894132885425,
                                      778.766689344363,
                                      1035.09203253450]),
                            columns=['ghi'],
                            index=apparent_solar_zenith)
    out = clearsky.haurwitz(data_in['apparent_zenith'])
    assert_frame_equal(expected, out)


def test_haurwitz_int_and_nan_zenith():
    # integer zenith must not truncate ghi; NaN zenith gives NaN ghi
    out = clearsky.haurwitz(pd.Series([30, 95]))
    assert_allclose(out['ghi'].values, [888.271335, 0.], rtol=1e-6)
    out = clearsky.haurwitz(pd.Series([30., np.nan]))
    assert np.isnan(out['ghi'].iloc[1])


def test_simplified_solis_scalar_elevation():
    expected = {}
    expected['ghi'] = 1064.653145
    expected['dni'] = 959.335463
    expected['dhi'] = 129.125602

    out = clearsky.simplified_solis(80)
    for k, v in expected.items():
        assert_allclose(expected[k], out[k])


def test_simplified_solis_scalar_neg_elevation():
    expected = {}
    expected['ghi'] = 0
    expected['dni'] = 0
    expected['dhi'] = 0

    out = clearsky.simplified_solis(-10)
    for k, v in expected.items():
        assert_allclose(expected[k], out[k])


def test_simplified_solis_series_elevation():
    expected = pd.DataFrame(
        np.array([[959.335463,  1064.653145,  129.125602]]),
        columns=['dni', 'ghi', 'dhi'])
    expected = expected[['ghi', 'dni', 'dhi']]

    out = clearsky.simplified_solis(pd.Series(80))
    assert_frame_equal(expected, out)


def test_simplified_solis_dni_extra():
    expected = pd.DataFrame(np.array([[963.555414,  1069.33637,  129.693603]]),
                            columns=['dni', 'ghi', 'dhi'])
    expected = expected[['ghi', 'dni', 'dhi']]

    out = clearsky.simplified_solis(80, dni_extra=pd.Series(1370))
    assert_frame_equal(expected, out)


def test_simplified_solis_pressure():
    expected = pd.DataFrame(np.
        array([[  964.26930718,  1067.96543669,   127.22841797],
               [  961.88811874,  1066.36847963,   128.1402539 ],
               [  959.58112234,  1064.81837558,   129.0304193 ]]),
                            columns=['dni', 'ghi', 'dhi'])
    expected = expected[['ghi', 'dni', 'dhi']]

    out = clearsky.simplified_solis(
        80, pressure=pd.Series([95000, 98000, 101000]))
    assert_frame_equal(expected, out)


def test_simplified_solis_aod700():
    expected = pd.DataFrame(np.
        array([[ 1056.61710493,  1105.7229086 ,    64.41747323],
               [ 1007.50558875,  1085.74139063,   102.96233698],
               [  959.3354628 ,  1064.65314509,   129.12560167],
               [  342.45810926,   638.63409683,    77.71786575],
               [   55.24140911,     7.5413313 ,     0.        ]]),
                            columns=['dni', 'ghi', 'dhi'])
    expected = expected[['ghi', 'dni', 'dhi']]

    aod700 = pd.Series([0.0, 0.05, 0.1, 1, 10])
    out = clearsky.simplified_solis(80, aod700=aod700)
    assert_frame_equal(expected, out)


def test_simplified_solis_precipitable_water():
    expected = pd.DataFrame(np.
        array([[ 1001.15353307,  1107.84678941,   128.58887606],
               [ 1001.15353307,  1107.84678941,   128.58887606],
               [  983.51027357,  1089.62306672,   129.08755996],
               [  959.3354628 ,  1064.65314509,   129.12560167],
               [  872.02335029,   974.18046717,   125.63581346]]),
                            columns=['dni', 'ghi', 'dhi'])
    expected = expected[['ghi', 'dni', 'dhi']]

    out = clearsky.simplified_solis(
        80, precipitable_water=pd.Series([0.0, 0.2, 0.5, 1.0, 5.0]))
    assert_frame_equal(expected, out)


def test_simplified_solis_small_scalar_pw():

    expected = {}
    expected['ghi'] = 1107.84678941
    expected['dni'] = 1001.15353307
    expected['dhi'] = 128.58887606

    out = clearsky.simplified_solis(80, precipitable_water=0.1)
    for k, v in expected.items():
        assert_allclose(expected[k], out[k])


def test_simplified_solis_return_arrays():
    expected = {}

    expected['ghi'] = np.array([[ 1148.40081325,   913.42330823],
                                [  965.48550828,   760.04527609]])

    expected['dni'] = np.array([[ 1099.25706525,   656.24601381],
                                [  915.31689149,   530.31697378]])

    expected['dhi'] = np.array([[   64.1063074 ,   254.6186615 ],
                                [   62.75642216,   232.21931597]])

    aod700 = np.linspace(0, 0.5, 2)
    precipitable_water = np.linspace(0, 10, 2)

    aod700, precipitable_water = np.meshgrid(aod700, precipitable_water)

    out = clearsky.simplified_solis(80, aod700, precipitable_water)

    for k, v in expected.items():
        assert_allclose(expected[k], out[k])


def test_simplified_solis_nans_arrays():

    # construct input arrays that each have 1 nan offset from each other,
    # the last point is valid for all arrays

    length = 6

    apparent_elevation = np.full(length, 80.)
    apparent_elevation[0] = np.nan

    aod700 = np.full(length, 0.1)
    aod700[1] = np.nan

    precipitable_water = np.full(length, 0.5)
    precipitable_water[2] = np.nan

    pressure = np.full(length, 98000.)
    pressure[3] = np.nan

    dni_extra = np.full(length, 1370.)
    dni_extra[4] = np.nan

    expected = {}
    expected['ghi'] = np.full(length, np.nan)
    expected['dni'] = np.full(length, np.nan)
    expected['dhi'] = np.full(length, np.nan)

    expected['ghi'][length-1] = 1096.022736
    expected['dni'][length-1] = 990.306854
    expected['dhi'][length-1] = 128.664594

    out = clearsky.simplified_solis(apparent_elevation, aod700,
                                    precipitable_water, pressure, dni_extra)

    for k, v in expected.items():
        assert_allclose(expected[k], out[k])


def test_simplified_solis_nans_series():

    # construct input arrays that each have 1 nan offset from each other,
    # the last point is valid for all arrays

    length = 6

    apparent_elevation = pd.Series(np.full(length, 80.))
    apparent_elevation[0] = np.nan

    aod700 = np.full(length, 0.1)
    aod700[1] = np.nan

    precipitable_water = np.full(length, 0.5)
    precipitable_water[2] = np.nan

    pressure = np.full(length, 98000.)
    pressure[3] = np.nan

    dni_extra = np.full(length, 1370.)
    dni_extra[4] = np.nan

    expected = {}
    expected['ghi'] = np.full(length, np.nan)
    expected['dni'] = np.full(length, np.nan)
    expected['dhi'] = np.full(length, np.nan)

    expected['ghi'][length-1] = 1096.022736
    expected['dni'][length-1] = 990.306854
    expected['dhi'][length-1] = 128.664594

    expected = pd.DataFrame.from_dict(expected)

    out = clearsky.simplified_solis(apparent_elevation, aod700,
                                    precipitable_water, pressure, dni_extra)

    assert_frame_equal(expected, out)


def test_linke_turbidity_corners():
    """Test Linke turbidity corners out of bounds."""
    months = pd.DatetimeIndex('%d/1/2016' % (m + 1) for m in range(12))

    def monthly_lt_nointerp(lat, lon, time=months):
        """monthly Linke turbidity factor without time interpolation"""
        return clearsky.lookup_linke_turbidity(
            time, lat, lon, interp_turbidity=False
        )

    # Northwest
    assert np.allclose(
        monthly_lt_nointerp(90, -180),
        [1.9, 1.9, 1.9, 2.0, 2.05, 2.05, 2.1, 2.1, 2.0, 1.95, 1.9, 1.9])
    # Southwest
    assert np.allclose(
        monthly_lt_nointerp(-90, -180),
        [1.35, 1.3, 1.45, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.4, 1.4, 1.3])
    # Northeast
    assert np.allclose(
        monthly_lt_nointerp(90, 180),
        [1.9, 1.9, 1.9, 2.0, 2.05, 2.05, 2.1, 2.1, 2.0, 1.95, 1.9, 1.9])
    # Southeast
    assert np.allclose(
        monthly_lt_nointerp(-90, 180),
        [1.35, 1.7, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.7])
    # test out of range exceptions at corners
    with pytest.raises(ValueError, match="out of range"):
        monthly_lt_nointerp(91, -122)  # exceeds max latitude
    with pytest.raises(ValueError, match="out of range"):
        monthly_lt_nointerp(38.2, 181)  # exceeds max longitude
    with pytest.raises(ValueError, match="out of range"):
        monthly_lt_nointerp(-91, -122)  # exceeds min latitude
    with pytest.raises(ValueError, match="out of range"):
        monthly_lt_nointerp(38.2, -181)  # exceeds min longitude


@pytest.fixture
def detect_clearsky_data():
    data_file = TESTS_DATA_DIR / 'detect_clearsky_data.csv'
    expected = pd.read_csv(
        data_file, index_col=0, parse_dates=True, comment='#')
    expected = expected.tz_localize('UTC').tz_convert('Etc/GMT+7')
    metadata = {}
    with data_file.open() as f:
        for line in f:
            if line.startswith('#'):
                key, value = line.strip('# \n').split(':')
                metadata[key] = float(value)
            else:
                break
    metadata['window_length'] = int(metadata['window_length'])
    loc = Location(metadata['latitude'], metadata['longitude'],
                   altitude=metadata['elevation'])
    # specify turbidity to guard against future lookup changes
    cs = loc.get_clearsky(expected.index, linke_turbidity=2.658197)
    return expected, cs


@pytest.fixture
def detect_clearsky_threshold_data():
    # this is (roughly) just a 2 hour period of the same data in
    # detect_clearsky_data (which only spans 30 minutes)
    data_file = TESTS_DATA_DIR / 'detect_clearsky_threshold_data.csv'
    expected = pd.read_csv(
        data_file, index_col=0, parse_dates=True, comment='#')
    expected = expected.tz_localize('UTC').tz_convert('Etc/GMT+7')
    metadata = {}
    with data_file.open() as f:
        for line in f:
            if line.startswith('#'):
                key, value = line.strip('# \n').split(':')
                metadata[key] = float(value)
            else:
                break
    metadata['window_length'] = int(metadata['window_length'])
    loc = Location(metadata['latitude'], metadata['longitude'],
                   altitude=metadata['elevation'])
    # specify turbidity to guard against future lookup changes
    cs = loc.get_clearsky(expected.index, linke_turbidity=2.658197)
    return expected, cs


def test_clearsky_get_threshold():
    out = clearsky._clearsky_get_threshold(4.5)
    expected = (58.75, 75, 64.375, -45, 80.0, 0.009375, 58.75)
    assert np.allclose(out, expected)


def test_clearsky_get_threshold_raises_error():
    with pytest.raises(ValueError, match='can only be used for inputs'):
        clearsky._clearsky_get_threshold(0.5)


def test_detect_clearsky_calls_threshold(mocker, detect_clearsky_threshold_data):
    threshold_spy = mocker.spy(clearsky, '_clearsky_get_threshold')
    expected, cs = detect_clearsky_threshold_data
    threshold_actual = clearsky.detect_clearsky(expected['GHI'], cs['ghi'],
                       infer_limits=True)
    assert threshold_spy.call_count == 1


def test_detect_clearsky(detect_clearsky_data):
    expected, cs = detect_clearsky_data
    clear_samples = clearsky.detect_clearsky(
        expected['GHI'], cs['ghi'], times=cs.index, window_length=10)
    assert_series_equal(expected['Clear or not'], clear_samples,
                        check_dtype=False, check_names=False)


def test_detect_clearsky_defaults(detect_clearsky_data):
    expected, cs = detect_clearsky_data
    clear_samples = clearsky.detect_clearsky(
        expected['GHI'], cs['ghi'])
    assert_series_equal(expected['Clear or not'], clear_samples,
                        check_dtype=False, check_names=False)


def test_detect_clearsky_components(detect_clearsky_data):
    expected, cs = detect_clearsky_data
    clear_samples, components, alpha = clearsky.detect_clearsky(
        expected['GHI'], cs['ghi'], times=cs.index, window_length=10,
        return_components=True)
    assert_series_equal(expected['Clear or not'], clear_samples,
                        check_dtype=False, check_names=False)
    assert isinstance(components, dict)
    assert np.allclose(alpha, 0.9633903181941296)


def test_detect_clearsky_iterations(detect_clearsky_data):
    expected, cs = detect_clearsky_data
    alpha = 1.0448
    with pytest.warns(RuntimeWarning):
        clear_samples = clearsky.detect_clearsky(
            expected['GHI'], cs['ghi']*alpha, max_iterations=1)
    assert clear_samples[:'2012-04-01 10:41:00'].all()
    assert not clear_samples['2012-04-01 10:42:00':].any()  # expected False
    clear_samples = clearsky.detect_clearsky(
        expected['GHI'], cs['ghi']*alpha, max_iterations=20)
    assert_series_equal(expected['Clear or not'], clear_samples,
                        check_dtype=False, check_names=False)


def test_detect_clearsky_kwargs(detect_clearsky_data):
    expected, cs = detect_clearsky_data
    clear_samples = clearsky.detect_clearsky(
        expected['GHI'], cs['ghi'], times=cs.index, window_length=10,
        mean_diff=1000, max_diff=1000, lower_line_length=-1000,
        upper_line_length=1000, var_diff=10, slope_dev=1000)
    assert clear_samples.all()


def test_detect_clearsky_window(detect_clearsky_data):
    expected, cs = detect_clearsky_data
    clear_samples = clearsky.detect_clearsky(
        expected['GHI'], cs['ghi'], window_length=3)
    expected = expected['Clear or not'].copy()
    expected.iloc[-3:] = 1
    assert_series_equal(expected, clear_samples,
                        check_dtype=False, check_names=False)


def test_detect_clearsky_time_interval(detect_clearsky_data):
    expected, cs = detect_clearsky_data
    u = np.arange(0, len(cs), 2)
    cs2 = cs.iloc[u]
    expected2 = expected.iloc[u]
    clear_samples = clearsky.detect_clearsky(
        expected2['GHI'], cs2['ghi'], window_length=6)
    assert_series_equal(expected2['Clear or not'], clear_samples,
                        check_dtype=False, check_names=False)


def test_detect_clearsky_arrays(detect_clearsky_data):
    expected, cs = detect_clearsky_data
    clear_samples = clearsky.detect_clearsky(
        expected['GHI'].values, cs['ghi'].values, times=cs.index,
        window_length=10)
    assert isinstance(clear_samples, np.ndarray)
    assert (clear_samples == expected['Clear or not'].values).all()


def test_detect_clearsky_irregular_times(detect_clearsky_data):
    expected, cs = detect_clearsky_data
    times = (
        cs.index
        .tz_convert(None)  # converted to UTC
        .to_numpy(copy=True)  # np.datetime64 + required writability
    )
    times[0] += pd.Timedelta(1, unit='s')
    times = pd.DatetimeIndex(times)
    match = "does not yet support unequal time intervals"
    with pytest.raises(NotImplementedError, match=match):
        clearsky.detect_clearsky(expected['GHI'].values, cs['ghi'].values,
                                 times, 10)


def test_detect_clearsky_missing_index(detect_clearsky_data):
    expected, cs = detect_clearsky_data
    with pytest.raises(ValueError):
        clearsky.detect_clearsky(expected['GHI'].values, cs['ghi'].values)


def test_detect_clearsky_not_enough_data(detect_clearsky_data):
    expected, cs = detect_clearsky_data
    with pytest.raises(ValueError, match='times has only'):
        clearsky.detect_clearsky(expected['GHI'], cs['ghi'], window_length=60)


def test_detect_clearsky_window_too_short(detect_clearsky_data):
    expected, cs = detect_clearsky_data
    with pytest.raises(ValueError, match="Samples per window of "):
        clearsky.detect_clearsky(expected['GHI'], cs['ghi'], window_length=2)


def test_detect_clearsky_infer_checks(detect_clearsky_threshold_data):
    # GH 2542
    expected, cs = detect_clearsky_threshold_data
    expected = expected.resample('10min').mean()
    cs = cs.resample('10min').mean()
    clearsky.detect_clearsky(expected['GHI'], cs['ghi'], infer_limits=True)


@pytest.mark.parametrize("window_length", [5, 10, 15, 20, 25])
def test_detect_clearsky_optimizer_not_failed(
    detect_clearsky_data, window_length
):
    expected, cs = detect_clearsky_data
    clear_samples = clearsky.detect_clearsky(
        expected["GHI"], cs["ghi"], window_length=window_length
    )
    assert isinstance(clear_samples, pd.Series)


@pytest.fixture
def detect_clearsky_helper_data():
    samples_per_window = 3
    sample_interval = 1
    x = pd.Series(np.arange(0, 7)**2.)
    # line length between adjacent points
    sqt = pd.Series(np.sqrt(np.array([np.nan, 2., 10., 26., 50., 82, 122.])))
    H = hankel(np.arange(samples_per_window),
               np.arange(samples_per_window-1, len(sqt)))
    return x, samples_per_window, sample_interval, H


def test__line_length_windowed(detect_clearsky_helper_data):
    x, samples_per_window, sample_interval, H = detect_clearsky_helper_data
    # sqt is hand-calculated assuming window=3
    # line length between adjacent points
    sqt = pd.Series(np.sqrt(np.array([np.nan, 2., 10., 26., 50., 82, 122.])))
    expected = {}
    expected['line_length'] = sqt + sqt.shift(-1)
    result = clearsky._line_length_windowed(
        x, H, samples_per_window, sample_interval)
    assert_series_equal(result, expected['line_length'])


def test__max_diff_windowed(detect_clearsky_helper_data):
    x, samples_per_window, sample_interval, H = detect_clearsky_helper_data
    expected = {}
    expected['max_diff'] = pd.Series(
        data=[np.nan, 3., 5., 7., 9., 11., np.nan], index=x.index)
    result = clearsky._max_diff_windowed(x, H, samples_per_window)
    assert_series_equal(result, expected['max_diff'])


def test__calc_stats(detect_clearsky_helper_data):
    x, samples_per_window, sample_interval, H = detect_clearsky_helper_data
    # stats are hand-computed assuming window = 3, sample_interval = 1,
    # and right-aligned labels
    mean_x = pd.Series(np.array([np.nan, np.nan, 5, 14, 29, 50, 77]) / 3.)
    max_x = pd.Series(np.array([np.nan, np.nan, 4, 9, 16, 25, 36]))
    diff_std = np.array([np.nan, np.nan, np.sqrt(2), np.sqrt(2), np.sqrt(2),
                         np.sqrt(2), np.sqrt(2)])
    slope_nstd = diff_std / mean_x
    slope = x.diff().shift(-1)
    expected = {}
    expected['mean'] = mean_x.shift(-1)  # shift to align to center
    expected['max'] = max_x.shift(-1)
    # slope between adjacent points
    expected['slope'] = slope
    expected['slope_nstd'] = slope_nstd.shift(-1)
    result = clearsky._calc_stats(
        x, samples_per_window, sample_interval, H)
    res_mean, res_max, res_slope_nstd, res_slope = result
    assert_series_equal(res_mean, expected['mean'])
    assert_series_equal(res_max, expected['max'])
    assert_series_equal(res_slope_nstd, expected['slope_nstd'])
    assert_series_equal(res_slope, expected['slope'])


def test_bird():
    """Test Bird/Hulstrom Clearsky Model"""
    times = pd.date_range(start='1/1/2015 0:00', end='12/31/2015 23:00',
                          freq='h')
    tz = -7  # test timezone
    gmt_tz = zoneinfo.ZoneInfo(f'Etc/GMT{-tz:+d}')  # noqa: E231
    times = times.tz_localize(gmt_tz)  # set timezone
    times_utc = times.tz_convert('UTC')
    # match test data from BIRD_08_16_2012.xls
    latitude = 40.
    longitude = -105.
    press_mB = 840.
    o3_cm = 0.3
    h2o_cm = 1.5
    aod_500nm = 0.1
    aod_380nm = 0.15
    b_a = 0.85
    alb = 0.2
    eot = solarposition.equation_of_time_spencer71(times_utc.day_of_year)
    hour_angle = solarposition.hour_angle(times, longitude, eot) - 0.5 * 15.
    declination = solarposition.declination_spencer71(times_utc.day_of_year)
    zenith = solarposition.solar_zenith_analytical(
        np.deg2rad(latitude), np.deg2rad(hour_angle), declination
    )
    zenith = np.rad2deg(zenith)
    airmass = atmosphere.get_relative_airmass(zenith, model='kasten1966')
    etr = irradiance.get_extra_radiation(times)
    # test Bird with time series data
    field_names = ('dni', 'direct_horizontal', 'ghi', 'dhi')
    irrads = clearsky.bird(
        zenith, airmass, aod_380nm, aod_500nm, h2o_cm, o3_cm, press_mB * 100.,
        etr, b_a, alb
    )
    Eb, Ebh, Gh, Dh = (irrads[_] for _ in field_names)
    data_path = TESTS_DATA_DIR / 'BIRD_08_16_2012.csv'
    testdata = pd.read_csv(data_path, usecols=range(1, 26), header=1).dropna()
    testdata[['DEC', 'EQT']] = testdata[['DEC', 'EQT']].shift(tz)
    testdata = testdata[:tz]
    end = 48 + tz
    testdata.index = times[1:end]
    assert np.allclose(testdata['DEC'], np.rad2deg(declination[1:end]))
    assert np.allclose(testdata['EQT'], eot[1:end], rtol=1e-4)
    assert np.allclose(testdata['Hour Angle'], hour_angle[1:end], rtol=1e-2)
    assert np.allclose(testdata['Zenith Ang'], zenith[1:end], rtol=1e-2)
    dawn = zenith < 88.
    dusk = testdata['Zenith Ang'] < 88.
    am = pd.Series(np.where(dawn, airmass, 0.), index=times).fillna(0.0)
    assert np.allclose(
        testdata['Air Mass'].where(dusk, 0.), am[1:end], rtol=1e-3
    )
    direct_beam = pd.Series(np.where(dawn, Eb, 0.), index=times).fillna(0.)
    assert np.allclose(
        testdata['Direct Beam'].where(dusk, 0.), direct_beam[1:end], rtol=1e-3
    )
    direct_horz = pd.Series(np.where(dawn, Ebh, 0.), index=times).fillna(0.)
    assert np.allclose(
        testdata['Direct Hz'].where(dusk, 0.), direct_horz[1:end], rtol=1e-3
    )
    global_horz = pd.Series(np.where(dawn, Gh, 0.), index=times).fillna(0.)
    assert np.allclose(
        testdata['Global Hz'].where(dusk, 0.), global_horz[1:end], rtol=1e-3
    )
    diffuse_horz = pd.Series(np.where(dawn, Dh, 0.), index=times).fillna(0.)
    assert np.allclose(
        testdata['Dif Hz'].where(dusk, 0.), diffuse_horz[1:end], rtol=1e-3
    )
    # repeat test with albedo as a Series
    alb_series = pd.Series(0.2, index=times)
    irrads = clearsky.bird(
        zenith, airmass, aod_380nm, aod_500nm, h2o_cm, o3_cm, press_mB * 100.,
        etr, b_a, alb_series
    )
    Eb, Ebh, Gh, Dh = (irrads[_] for _ in field_names)
    direct_beam = pd.Series(np.where(dawn, Eb, 0.), index=times).fillna(0.)
    assert np.allclose(
        testdata['Direct Beam'].where(dusk, 0.), direct_beam[1:end], rtol=1e-3
    )
    direct_horz = pd.Series(np.where(dawn, Ebh, 0.), index=times).fillna(0.)
    assert np.allclose(
        testdata['Direct Hz'].where(dusk, 0.), direct_horz[1:end], rtol=1e-3
    )
    global_horz = pd.Series(np.where(dawn, Gh, 0.), index=times).fillna(0.)
    assert np.allclose(
        testdata['Global Hz'].where(dusk, 0.), global_horz[1:end], rtol=1e-3
    )
    diffuse_horz = pd.Series(np.where(dawn, Dh, 0.), index=times).fillna(0.)
    assert np.allclose(
        testdata['Dif Hz'].where(dusk, 0.), diffuse_horz[1:end], rtol=1e-3
    )

    # test keyword parameters
    irrads2 = clearsky.bird(
        zenith, airmass, aod_380nm, aod_500nm, h2o_cm, dni_extra=etr
    )
    Eb2, Ebh2, Gh2, Dh2 = (irrads2[_] for _ in field_names)
    data_path = TESTS_DATA_DIR / 'BIRD_08_16_2012_patm.csv'
    testdata2 = pd.read_csv(data_path, usecols=range(1, 26), header=1).dropna()
    testdata2[['DEC', 'EQT']] = testdata2[['DEC', 'EQT']].shift(tz)
    testdata2 = testdata2[:tz]
    testdata2.index = times[1:end]
    direct_beam2 = pd.Series(np.where(dawn, Eb2, 0.), index=times).fillna(0.)
    assert np.allclose(
        testdata2['Direct Beam'].where(dusk, 0.), direct_beam2[1:end],
        rtol=1e-3
    )
    direct_horz2 = pd.Series(np.where(dawn, Ebh2, 0.), index=times).fillna(0.)
    assert np.allclose(
        testdata2['Direct Hz'].where(dusk, 0.), direct_horz2[1:end], rtol=1e-3
    )
    global_horz2 = pd.Series(np.where(dawn, Gh2, 0.), index=times).fillna(0.)
    assert np.allclose(
        testdata2['Global Hz'].where(dusk, 0.), global_horz2[1:end], rtol=1e-3
    )
    diffuse_horz2 = pd.Series(np.where(dawn, Dh2, 0.), index=times).fillna(0.)
    assert np.allclose(
        testdata2['Dif Hz'].where(dusk, 0.), diffuse_horz2[1:end], rtol=1e-3
    )
    # test scalars just at noon
    # XXX: calculations start at 12am so noon is at index = 12
    irrads3 = clearsky.bird(
        zenith[12], airmass[12], aod_380nm, aod_500nm, h2o_cm,
        dni_extra=etr.iloc[12]
    )
    Eb3, Ebh3, Gh3, Dh3 = (irrads3[_] for _ in field_names)
    # XXX: testdata starts at 1am so noon is at index = 11
    np.allclose(
        [Eb3, Ebh3, Gh3, Dh3],
        testdata2[['Direct Beam', 'Direct Hz',
                   'Global Hz', 'Dif Hz']].iloc[11],
        rtol=1e-3)


def test_rest2_optical_mass_rayleigh():
    # the Rayleigh optical mass matches get_relative_airmass('gueymard2003')
    zenith = np.array([0., 30., 60., 80., 89.])
    expected = atmosphere.get_relative_airmass(zenith, model='gueymard2003')
    actual = clearsky._rest2_optical_mass(zenith, 0.48353, 0.095846, 96.741,
                                          1.754)
    assert_allclose(actual, expected, rtol=1e-12)


def test_rest2_array():
    zenith = np.array([0., 30., 60., 80., 89.])
    out = clearsky.rest2(zenith, angstrom_alpha1=1.2, angstrom_alpha2=1.4,
                         angstrom_beta=0.08, precipitable_water=1.5,
                         ozone=0.32, nitrogen_dioxide=0.0005,
                         pressure=90000., albedo=0.25, dni_extra=1400.)
    assert_allclose(out['ghi'], [1120.5437292802, 949.3289304072,
                                 492.860820357, 124.5523418013,
                                 6.9247449256], rtol=1e-8)
    assert_allclose(out['dni'], [947.6294081079, 909.0205609496,
                                 740.3795349568, 373.306683052,
                                 27.3079407662], rtol=1e-8)
    assert_allclose(out['dhi'], [172.9143211723, 162.0940320624,
                                 122.6710528786, 59.7283165784,
                                 6.4481556444], rtol=1e-8)
    assert_allclose(out['ghi'],
                    out['dni'] * np.cos(np.radians(zenith)) + out['dhi'])


def test_rest2_scalar():
    out = clearsky.rest2(30., 1.3, 1.3, 0.1, 1.5)
    expected = {'ghi': 912.0602846197, 'dni': 850.1146160562,
                'dhi': 175.8394309866}
    for key, value in expected.items():
        assert np.isscalar(out[key])
        assert_allclose(out[key], value, rtol=1e-8)


def test_rest2_series():
    index = pd.date_range('2020-06-01 10:00', periods=4, freq='h')
    zenith = pd.Series([30., 95., np.nan, 60.], index=index)
    out = clearsky.rest2(zenith, 1.3, 1.3, 0.1, 1.5)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ['ghi', 'dni', 'dhi']
    expected = clearsky.rest2(np.array([30., 60.]), 1.3, 1.3, 0.1, 1.5)
    for key in ['ghi', 'dni', 'dhi']:
        assert_allclose(out[key].iloc[[0, 3]], expected[key])
        # zero at night, NaN for NaN zenith
        assert out[key].iloc[1] == 0
        assert np.isnan(out[key].iloc[2])


def test_rest2_series_inputs_integer_zenith():
    # integer zenith is not truncated, Series inputs keep the index
    index = pd.date_range('2020-06-01 10:00', periods=3, freq='h')
    zenith = pd.Series([0, 45, 120], index=index)
    out = clearsky.rest2(zenith, pd.Series(1.3, index), 1.3,
                         pd.Series(0.1, index), pd.Series(1.5, index),
                         albedo=pd.Series(0.2, index))
    assert out.index.equals(index)
    expected = clearsky.rest2(np.array([0., 45., 120.]), 1.3, 1.3, 0.1, 1.5)
    for key in ['ghi', 'dni', 'dhi']:
        assert_allclose(out[key].to_numpy(), expected[key])


def test_rest2_clean_dry_atmosphere():
    # without aerosols, water vapor, ozone and NO2, DNI depends only on
    # Rayleigh scattering and uniformly mixed gases
    zenith = np.array([0., 45., 75.])
    out = clearsky.rest2(zenith, 1.3, 1.3, angstrom_beta=0.,
                         precipitable_water=0., ozone=0.,
                         nitrogen_dioxide=0., albedo=0.)
    m = atmosphere.get_relative_airmass(zenith, model='gueymard2003')
    t_r1 = (1 + 1.8169*m - 0.033454*m**2) / (1 + 2.063*m + 0.31978*m**2)
    t_g1 = ((1 + 0.95885*m + 0.012871*m**2)
            / (1 + 0.96321*m + 0.015455*m**2))
    t_r2 = (1 - 0.010394*m) / (1 - 0.00011042*m**2)
    t_g2 = (1 + 0.27284*m - 0.00063699*m**2) / (1 + 0.30306*m)
    expected_dni = 635.4 * t_r1 * t_g1 + 709.7 * t_r2 * t_g2
    assert_allclose(out['dni'], expected_dni, rtol=1e-10)
    # diffuse is then only from Rayleigh scattering
    b_r1 = 0.5 * (0.89013 - 0.0049558*m + 0.000045721*m**2)
    cosz = np.cos(np.radians(zenith))
    expected_dhi = cosz * (635.4 * t_g1 * b_r1 * (1 - t_r1)
                           + 709.7 * t_g2 * 0.5 * (1 - t_r2))
    assert_allclose(out['dhi'], expected_dhi, rtol=1e-10)


def test_rest2_input_sensitivity():
    base = clearsky.rest2(30., 1.3, 1.3, 0.1, 1.5)
    # more aerosol, water vapor, ozone or NO2 decreases DNI
    for kwargs in [{'angstrom_beta': 0.2}, {'precipitable_water': 3.},
                   {'ozone': 0.45}, {'nitrogen_dioxide': 0.01}]:
        args = {'angstrom_beta': 0.1, 'precipitable_water': 1.5}
        args.update(kwargs)
        out = clearsky.rest2(30., 1.3, 1.3, **args)
        assert out['dni'] < base['dni']
    # albedo increases diffuse only
    out = clearsky.rest2(30., 1.3, 1.3, 0.1, 1.5, albedo=0.6)
    assert out['dni'] == base['dni']
    assert out['dhi'] > base['dhi']
    # lower pressure (higher altitude) increases DNI
    out = clearsky.rest2(30., 1.3, 1.3, 0.1, 1.5, pressure=80000.)
    assert out['dni'] > base['dni']
    # irradiance is proportional to dni_extra
    out = clearsky.rest2(30., 1.3, 1.3, 0.1, 1.5, dni_extra=1366.1 * 1.03)
    for key in ['ghi', 'dni', 'dhi']:
        assert_allclose(out[key], base[key] * 1.03)


def test_rest2_no_aerosol():
    # with beta = 0, DNI does not depend on the Angstrom exponents
    a = clearsky.rest2(30., 0.5, 2.0, 0., 1.5)
    b = clearsky.rest2(30., 2.0, 0.5, 0., 1.5)
    assert_allclose(a['dni'], b['dni'])
