import pandas as pd
import pytest

from pvlib import solarposition
from pvlib.iotools import surfrad
from tests.conftest import (
    TESTS_DATA_DIR,
    assert_frame_equal,
    RERUNS,
    RERUNS_DELAY,
)

testfile = TESTS_DATA_DIR / 'surfrad-slv16001.dat'
network_testfile = ('ftp://aftp.cmdl.noaa.gov/data/radiation/surfrad/'
                    'Alamosa_CO/2016/slv16001.dat')
https_testfile = ('https://gml.noaa.gov/aftp/data/radiation/surfrad/'
                  'Alamosa_CO/2016/slv16001.dat')


@pytest.mark.remote_data
@pytest.mark.flaky(reruns=RERUNS, reruns_delay=RERUNS_DELAY)
def test_read_surfrad_network():
    # If this test begins failing, SURFRAD's data structure or data
    # archive may have changed.
    local_data, _ = surfrad.read_surfrad(testfile)
    network_data, _ = surfrad.read_surfrad(network_testfile)
    assert local_data.equals(network_data)


@pytest.mark.remote_data
@pytest.mark.flaky(reruns=RERUNS, reruns_delay=RERUNS_DELAY)
def test_read_surfrad_https():
    # Test reading of https files.
    # If this test begins failing, SURFRAD's data structure or data
    # archive may have changed.
    local_data, _ = surfrad.read_surfrad(testfile)
    network_data, _ = surfrad.read_surfrad(https_testfile)
    assert local_data.equals(network_data)


def test_read_surfrad_columns_no_map():
    data, _ = surfrad.read_surfrad(testfile, map_variables=False)
    assert 'zen' in data.columns
    assert 'temp' in data.columns
    assert 'par' in data.columns
    assert 'pressure' in data.columns


def test_read_surfrad_columns_map():
    data, _ = surfrad.read_surfrad(testfile)
    assert 'solar_zenith' in data.columns
    assert 'ghi' in data.columns
    assert 'ghi_flag' in data.columns
    assert 'dni' in data.columns
    assert 'dni_flag' in data.columns
    assert 'dhi' in data.columns
    assert 'dhi_flag' in data.columns
    assert 'wind_direction' in data.columns
    assert 'wind_direction_flag' in data.columns
    assert 'wind_speed' in data.columns
    assert 'wind_speed_flag' in data.columns
    assert 'temp_air' in data.columns
    assert 'temp_air_flag' in data.columns


def test_format_index():
    start = pd.Timestamp('20160101 00:00')
    expected = pd.date_range(start=start, periods=1440, freq='1min', tz='UTC')
    actual, _ = surfrad.read_surfrad(testfile)
    assert actual.index.equals(expected)


def test_read_surfrad_metadata():
    expected = {'name': 'Alamosa',
                'latitude': 37.70,
                'longitude': -105.92,
                'elevation': 2317,
                'surfrad_version': 1,
                'tz': 'UTC'}
    _, metadata = surfrad.read_surfrad(testfile)
    assert metadata == expected


def test_read_surfrad_longitude_sign(tmp_path):
    # Regression test for GH #3004: NOAA SURFRAD files before 2015-03-25
    # (and all other stations) report negative longitude, whereas later
    # Alamosa (slv) files omit the minus sign. Both must yield negative
    # longitude consistent with solarposition and the file's solar_zenith.
    data, meta = surfrad.read_surfrad(testfile)
    assert meta['longitude'] == -105.92

    noon = data.index[data.index.hour == 19][:1]
    calc_zenith = solarposition.get_solarposition(
        noon, meta['latitude'], meta['longitude']
    )['zenith'].iloc[0]
    assert abs(calc_zenith - data.loc[noon[0], 'solar_zenith']) < 0.5

    # Files that already include a negative longitude must stay negative.
    raw_lines = testfile.read_text().splitlines()
    raw_lines[1] = raw_lines[1].replace('105.92', '-105.92', 1)
    neg_file = tmp_path / 'surfrad-slv-neg.dat'
    neg_file.write_text('\n'.join(raw_lines) + '\n')
    _, neg_meta = surfrad.read_surfrad(neg_file)
    assert neg_meta['longitude'] == -105.92


def test_get_surfrad_map_variables_false(monkeypatch):
    # get_surfrad documents that map_variables is passed through to
    # read_surfrad, so asking for the raw column names must not rename them
    read_surfrad = surfrad.read_surfrad

    def read_local(filename, map_variables=True):
        return read_surfrad(testfile, map_variables=map_variables)

    monkeypatch.setattr(surfrad, "read_surfrad", read_local)
    data, _ = surfrad.get_surfrad('slv', '2016-01-01', '2016-01-01',
                                  map_variables=False)
    assert 'zen' in data.columns
    assert 'temp' in data.columns
    assert 'solar_zenith' not in data.columns
    assert 'temp_air' not in data.columns


@pytest.mark.remote_data
@pytest.mark.flaky(reruns=RERUNS, reruns_delay=RERUNS_DELAY)
def test_get_surfrad():
    df, meta = surfrad.get_surfrad('slv', '2016-01-01', '2016-01-01')

    assert meta['station'] == 'slv'
    assert isinstance(meta['filenames'], list)

    assert len(df) == 1440
    assert df.index[0] == pd.to_datetime('2016-01-01 00:00+00:00')
    assert df.index[-1] == pd.to_datetime('2016-01-01 23:59+00:00')

    expected, _ = surfrad.read_surfrad(testfile)
    assert_frame_equal(df, expected)


@pytest.mark.remote_data
@pytest.mark.flaky(reruns=RERUNS, reruns_delay=RERUNS_DELAY)
def test_get_surfrad_missing_day():
    # SURFRAD's Alamosa station data begins 2014-07-28 (slv14209.dat), so
    # requesting the day before that will raise a warning
    message = 'The following file was not found: slv/2014/slv14208.dat'
    with pytest.warns(UserWarning, match=message):
        df, meta = surfrad.get_surfrad('slv', '2014-07-27', '2014-07-28')

    # but the data for 2014-07-28 is still returned
    assert not df.empty


@pytest.mark.remote_data
@pytest.mark.flaky(reruns=RERUNS, reruns_delay=RERUNS_DELAY)
def test_get_surfrad_no_data():
    message = "No data retrieved for station 'xxx'"
    with pytest.warns(UserWarning):
        with pytest.raises(ValueError, match=message):
            surfrad.get_surfrad('xxx', '2016-01-01', '2016-01-01')
