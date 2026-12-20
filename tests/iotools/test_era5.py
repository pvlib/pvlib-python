"""
tests for pvlib/iotools/era5.py
"""

import pandas as pd
import numpy as np
import pytest
from unittest.mock import Mock
import pvlib
import requests
import os
from tests.conftest import (
    RERUNS,
    RERUNS_DELAY,
    assert_index_equal,
    requires_ecmwf_credentials,
)


@pytest.fixture
def params():
    api_key = os.environ["ECMWF_API_KEY"]

    return {
        'latitude': 40.01, 'longitude': -80.01,
        'start': '2020-06-01', 'end': '2020-06-01',
        # Test a mix of pvlib and ERA5 variable names
        'variables': [
            'ghi', 'temp_air', 'total_sky_direct_solar_radiation_at_surface'],
        'api_key': api_key,
    }


@pytest.fixture
def expected():
    index = pd.date_range("2020-06-01 00:00", "2020-06-01 23:59", freq="h",
                          tz="UTC")
    index.name = 'valid_time'
    temp_air = [16.6, 15.2, 13.5, 11.2, 10.8, 9.1, 7.3, 6.8, 7.6, 7.4, 8.5,
                8.1, 9.8, 11.5, 14.1, 17.4, 18.3, 20., 20.7, 20.9, 21.5,
                21.6, 21., 20.7]
    ghi = [153., 18.4, 0., 0., 0., 0., 0., 0., 0., 0., 0., 60., 229.5,
           427.8, 620.1, 785.5, 910.1, 984.2, 1005.9, 962.4, 844.1, 685.2,
           526.9, 331.4]
    bhi = [102.6, 8.3, 0., 0., 0., 0., 0., 0., 0., 0., 0., 34.9, 167.8, 345.6,
           524.3, 679.5, 796.1, 866.1, 893.4, 841.7, 724., 539.6, 415.1,
           239.6]
    df = pd.DataFrame({'temp_air': temp_air, 'ghi': ghi, 'bhi': bhi},
                      index=index)
    return df


@requires_ecmwf_credentials
@pytest.mark.remote_data
@pytest.mark.flaky(reruns=RERUNS, reruns_delay=RERUNS_DELAY)
def test_get_era5(params, expected):
    df, meta = pvlib.iotools.get_era5(**params)
    pd.testing.assert_frame_equal(df, expected, check_freq=False, atol=0.1)
    assert np.isclose(meta['longitude'], -80.0)
    assert np.isclose(meta['latitude'], 40.0)
    assert isinstance(meta['jobID'], str)


@requires_ecmwf_credentials
@pytest.mark.remote_data
@pytest.mark.flaky(reruns=RERUNS, reruns_delay=RERUNS_DELAY)
def test_get_era5_land(params, expected):
    params['dataset'] = "reanalysis-era5-land-timeseries"
    # ghi and temp_air belong to different parameter groups and are
    # returned by ERA5-Land as separate CSV files (bhi is not available)
    params['variables'] = ['ghi', 'temp_air']
    df, meta = pvlib.iotools.get_era5(**params)
    assert np.isclose(meta['longitude'], -80.0)
    assert np.isclose(meta['latitude'], 40.0)
    assert_index_equal(df.index, expected.index)
    assert set(df.columns) == {'ghi', 'temp_air'}
    assert df.notna().all().all()


@requires_ecmwf_credentials
@pytest.mark.remote_data
@pytest.mark.flaky(reruns=RERUNS, reruns_delay=RERUNS_DELAY)
def test_get_era5_timezone(params, expected):
    params['start'] = pd.to_datetime(params['start']).tz_localize('Etc/GMT+8')
    params['end'] = pd.to_datetime(params['end']).tz_localize('Etc/GMT+8')
    df, meta = pvlib.iotools.get_era5(**params)
    pd.testing.assert_frame_equal(df, expected, check_freq=False, atol=0.1)
    assert meta['longitude'] == -80.0
    assert meta['latitude'] == 40.0
    assert isinstance(meta['jobID'], str)


@requires_ecmwf_credentials
@pytest.mark.remote_data
@pytest.mark.flaky(reruns=RERUNS, reruns_delay=RERUNS_DELAY)
def test_get_era5_map_variables(params, expected):
    df, meta = pvlib.iotools.get_era5(**params, map_variables=False)
    expected = expected.rename(columns={
        'temp_air': 't2m', 'ghi': 'ssrd', "bhi": "fdir"})
    df['t2m'] -= 273.15  # apply unit conversions manually
    df['ssrd'] /= 3600
    df['fdir'] /= 3600
    pd.testing.assert_frame_equal(df, expected, check_freq=False, atol=0.1)
    assert meta['longitude'] == -80.0
    assert meta['latitude'] == 40.0
    assert isinstance(meta['jobID'], str)


@requires_ecmwf_credentials
@pytest.mark.remote_data
@pytest.mark.flaky(reruns=RERUNS, reruns_delay=RERUNS_DELAY)
def test_get_era5_error(params):
    params['variables'] = ['nonexistent']
    match = 'Request failed. Please check the ECMWF website'
    with pytest.raises(Exception, match=match):
        df, meta = pvlib.iotools.get_era5(**params)


@requires_ecmwf_credentials
@pytest.mark.remote_data
@pytest.mark.flaky(reruns=RERUNS, reruns_delay=RERUNS_DELAY)
def test_get_era5_timeout(params):
    match = 'Request timed out. Try increasing'
    with pytest.raises(requests.exceptions.Timeout, match=match):
        df, meta = pvlib.iotools.get_era5(**params, timeout=1)


def test_get_era5_poll_timeout_includes_request_time(monkeypatch):
    """The timeout bounds the whole wait for the job, not just the sleeps.

    Status requests that take time count towards it, so the call cannot run
    past the documented wait (GH #3033).
    """
    from pvlib.iotools import era5

    clock = Mock()
    clock.monotonic.return_value = 0.0

    def advance(seconds):
        clock.monotonic.return_value += seconds

    def pending(*args, **kwargs):
        advance(0.5)
        return Mock(json=Mock(return_value={"status": "running"}))

    clock.sleep.side_effect = advance
    monkeypatch.setattr(era5, "time", clock)

    job = Mock(ok=True, json=Mock(return_value={"jobID": "test"}))
    monkeypatch.setattr(era5.requests, "post", Mock(return_value=job))
    monkeypatch.setattr(era5.requests, "get", Mock(side_effect=pending))

    with pytest.raises(requests.exceptions.Timeout,
                       match='Request timed out. Try increasing'):
        era5.get_era5(40, -80, "2024-01-01", "2024-01-01", ["temp_air"],
                      "dummy", timeout=2)

    assert clock.monotonic() <= 2.0


def test__m_to_cm():
    from pvlib.iotools.era5 import _m_to_cm
    assert _m_to_cm(0.01) == 1  # 0.01 m = 1 cm
