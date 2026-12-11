"""
The ``clearsky`` module contains several methods
to calculate clear sky GHI, DNI, and DHI.
"""

import os
import calendar

import numpy as np
import pandas as pd
from scipy.linalg import hankel
import h5py

from pvlib import atmosphere, tools
from pvlib.tools import _degrees_to_index


def ineichen(apparent_zenith, airmass_absolute, linke_turbidity,
             altitude=0, dni_extra=1364., perez_enhancement=False):
    '''
    Determine clear-sky GHI, DNI, and DHI using the Ineichen/Perez model.

    The Ineichen and Perez clear sky model [1]_ [2]_ estimates global
    horizontal irradiance (GHI) and direct normal irradiance (DNI). Diffuse
    horizontal irradiance (DHI) is then computed as DHI = GHI - DNI*cos(zenith)
    Analysis of clear sky models found the Ineichen/Perez model to have
    excellent performance with a minimal input data set [3]_.

    The Ineichen/Perez model requires Linke turbidity as input. Monthly
    averages of gridded Linke turbidity (historical data from SoDa [4]_, [5]_)
    are available using :py:func:`~pvlib.clearsky.lookup_linke_turbidity`.

    Parameters
    -----------
    apparent_zenith : numeric
        Refraction-corrected solar zenith angle. [°]

    airmass_absolute : numeric
        Pressure-corrected airmass. [unitless]

    linke_turbidity : numeric
        Linke turbidity. [unitless]

    altitude : numeric, default 0
        Altitude above sea level. [m]

    dni_extra : numeric, default 1364 Wm⁻²
        Extraterrestrial irradiance.

    perez_enhancement : bool, default False
        If ``True``, the Perez enhancement factor is applied.
        The Perez enhancement factor may produce spurious results when
        the Sun is near the horizon and the airmass is high.
        See https://github.com/pvlib/pvlib-python/issues/435

    Returns
    -------
    clearsky : DataFrame (if Series input) or dict of arrays
        Contains the columns/keys ``'dhi', 'dni', 'ghi'``, with the same
        unit as the input parameter ``dni_extra``.

    See also
    --------
    lookup_linke_turbidity
    pvlib.location.Location.get_clearsky

    References
    ----------
    .. [1] P. Ineichen and R. Perez, "A New airmass independent formulation for
       the Linke turbidity coefficient", Solar Energy, vol 73, pp. 151-157,
       2002.

    .. [2] R. Perez et. al., "A New Operational Model for Satellite-Derived
       Irradiances: Description and Validation", Solar Energy, vol 73, pp.
       307-317, 2002.

    .. [3] M. Reno, C. Hansen, and J. Stein, "Global Horizontal Irradiance
       Clear Sky Models: Implementation and Analysis", Sandia National
       Laboratories, SAND2012-2389, 2012.

    .. [4] https://www.soda-pro.com/help/general-knowledge/linke-turbidity-factor
       (accessed February 2, 2024).

    .. [5] J. Remund, et. al., "Worldwide Linke Turbidity Information", Proc.
       ISES Solar World Congress, June 2003. Goteborg, Sweden.

    Examples
    --------
    See :ref:`Clearsky modeling examples <clearsky-examples>`

    '''  # noqa: E501

    # ghi is calculated using either the equations in [1] by setting
    # perez_enhancement=False (default behavior) or using the model
    # in [2] by setting perez_enhancement=True.

    # The NaN handling is a little subtle. The AM input is likely to
    # have NaNs that we'll want to map to 0s in the output. However, we
    # want NaNs in other inputs to propagate through to the output. This
    # is accomplished by judicious use and placement of np.maximum,
    # np.minimum, and np.fmax

    # use max so that nighttime values will result in 0s instead of
    # negatives. propagates nans.
    cos_zenith = np.maximum(tools.cosd(apparent_zenith), 0)

    tl = linke_turbidity

    fh1 = np.exp(-altitude/8000.)
    fh2 = np.exp(-altitude/1250.)
    cg1 = 5.09e-05 * altitude + 0.868
    cg2 = 3.92e-05 * altitude + 0.0387

    ghi = np.exp(-cg2*airmass_absolute*(fh1 + fh2*(tl - 1)))

    # https://github.com/pvlib/pvlib-python/issues/435
    if perez_enhancement:
        ghi *= np.exp(0.01*airmass_absolute**1.8)

    # use fmax to map airmass nans to 0s. multiply and divide by tl to
    # reinsert tl nans
    ghi = cg1 * dni_extra * cos_zenith * tl / tl * np.fmax(ghi, 0)

    # From [1] (Following [2] leads to 0.664 + 0.16268 / fh1)
    # See https://github.com/pvlib/pvlib-python/pull/808
    b = 0.664 + 0.163/fh1
    # BncI = "normal beam clear sky radiation"
    bnci = b * np.exp(-0.09 * airmass_absolute * (tl - 1))
    bnci = dni_extra * np.fmax(bnci, 0)

    # "empirical correction" SE 73, 157 & SE 73, 312.
    bnci_2 = ((1 - (0.1 - 0.2*np.exp(-tl))/(0.1 + 0.882/fh1)) /
              cos_zenith)
    bnci_2 = ghi * np.fmin(np.fmax(bnci_2, 0), 1e20)

    dni = np.minimum(bnci, bnci_2)

    dhi = ghi - dni*cos_zenith

    irrads = {}
    irrads['ghi'] = ghi
    irrads['dni'] = dni
    irrads['dhi'] = dhi

    if isinstance(dni, pd.Series):
        irrads = pd.DataFrame.from_dict(irrads)

    return irrads


def lookup_linke_turbidity(time, latitude, longitude, filepath=None,
                           interp_turbidity=True):
    """
    Look up the Linke Turibidity from the ``LinkeTurbidities.h5``
    data file supplied with pvlib.

    Parameters
    ----------
    time : pandas.DatetimeIndex

    latitude : float or int

    longitude : float or int

    filepath : string, optional
        The path to the ``.h5`` file.

    interp_turbidity : bool, default True
        If ``True``, interpolates the monthly Linke turbidity values
        found in ``LinkeTurbidities.h5`` to daily values.

    Returns
    -------
    turbidity : Series

    Notes
    -----
    Linke turbidity is obtained from a file of historical monthly averages.
    The returned value for each time is either the monthly value or an
    interpolated value to smooth the transition between months.
    Interpolation is done on the day of year as determined by UTC.
    """

    # The .h5 file 'LinkeTurbidities.h5' contains a single 2160 x 4320 x 12
    # matrix of type uint8 called 'LinkeTurbidity'. The rows represent global
    # latitudes from 90 to -90 degrees; the columns represent global longitudes
    # from -180 to 180; and the depth (third dimension) represents months of
    # the year from January (1) to December (12). To determine the Linke
    # turbidity for a position on the Earth's surface for a given month do the
    # following: LT = LinkeTurbidity(LatitudeIndex, LongitudeIndex, month).
    # Note that the numbers within the matrix are 20 * Linke Turbidity,
    # so divide the number from the file by 20 to get the
    # turbidity.

    # The nodes of the grid are 5' (1/12=0.0833[arcdeg]) apart.
    # From Section 8 of Aerosol optical depth and Linke turbidity climatology
    # http://www.meteonorm.com/images/uploads/downloads/ieashc36_report_TL_AOD_climatologies.pdf
    # 1st row: 89.9583 S, 2nd row: 89.875 S
    # 1st column: 179.9583 W, 2nd column: 179.875 W

    if filepath is None:
        pvlib_path = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(pvlib_path, 'data', 'LinkeTurbidities.h5')

    latitude_index = _degrees_to_index(latitude, coordinate='latitude')
    longitude_index = _degrees_to_index(longitude, coordinate='longitude')

    with h5py.File(filepath, 'r') as lt_h5_file:
        lts = lt_h5_file['LinkeTurbidity'][latitude_index, longitude_index]

    if interp_turbidity:
        linke_turbidity = _interpolate_turbidity(lts, time)
    else:
        months = tools._pandas_to_utc(time).month - 1
        linke_turbidity = pd.Series(lts[months], index=time)

    linke_turbidity /= 20.

    return linke_turbidity


def _interpolate_turbidity(lts, time):
    """
    Interpolated monthly Linke turbidity onto daily values.

    Parameters
    ----------
    lts : np.array
        Monthly Linke turbidity values.
    time : pd.DatetimeIndex
        Times to be interpolated onto.

    Returns
    -------
    linke_turbidity : pd.Series
        The interpolated turbidity.
    """
    # Data covers 1 year. Assume that data corresponds to the value at the
    # middle of each month. This means that we need to add previous Dec and
    # next Jan to the array so that the interpolation will work for
    # Jan 1 - Jan 15 and Dec 16 - Dec 31.
    lts_concat = np.concatenate([[lts[-1]], lts, [lts[0]]])

    time_utc = tools._pandas_to_utc(time)

    isleap = time_utc.is_leap_year

    dayofyear = time_utc.day_of_year
    days_leap = _calendar_month_middles(2016)
    days_no_leap = _calendar_month_middles(2015)

    # Then we map the month value to the day of year value.
    # Do it for both leap and non-leap years.
    lt_leap = np.interp(dayofyear, days_leap, lts_concat)
    lt_no_leap = np.interp(dayofyear, days_no_leap, lts_concat)
    linke_turbidity = np.where(isleap, lt_leap, lt_no_leap)

    linke_turbidity = pd.Series(linke_turbidity, index=time)

    return linke_turbidity


def _calendar_month_middles(year):
    """List of middle day of each month, used by Linke turbidity lookup"""
    # remove mdays[0] since January starts at mdays[1]
    # make local copy of mdays since we need to change
    # February for leap years
    mdays = np.array(calendar.mdays[1:])
    ydays = 365
    # handle leap years
    if calendar.isleap(year):
        mdays[1] = mdays[1] + 1
        ydays = 366
    middles = np.concatenate(
        [[-calendar.mdays[-1] / 2.0],  # Dec last year
         np.cumsum(mdays) - np.array(mdays) / 2.,  # this year
         [ydays + calendar.mdays[1] / 2.0]])  # Jan next year
    return middles


def haurwitz(apparent_zenith):
    '''
    Determine clear sky GHI using the Haurwitz model.

    Implements the Haurwitz clear sky model for global horizontal
    irradiance (GHI) as presented in [1, 2]. A report on clear
    sky models found the Haurwitz model to have the best performance
    in terms of average monthly error among models which require only
    zenith angle [3].

    Parameters
    ----------
    apparent_zenith : Series
        The apparent (refraction corrected) sun zenith angle
        in degrees.

    Returns
    -------
    ghi : DataFrame
        The modeled global horizonal irradiance in W/m^2 provided
        by the Haurwitz clear-sky model.

    References
    ----------

    .. [1] B. Haurwitz, "Insolation in Relation to Cloudiness and Cloud
       Density," Journal of Meteorology, vol. 2, pp. 154-166, 1945.

    .. [2] B. Haurwitz, "Insolation in Relation to Cloud Type," Journal of
       Meteorology, vol. 3, pp. 123-124, 1946.

    .. [3] M. Reno, C. Hansen, and J. Stein, "Global Horizontal Irradiance
       Clear Sky Models: Implementation and Analysis", Sandia National
       Laboratories, SAND2012-2389, 2012.
    '''

    zenith = apparent_zenith.values
    cos_zenith = tools.cosd(zenith)
    ghi_clear = np.zeros_like(zenith, dtype=float)
    ghi_clear[np.isnan(zenith)] = np.nan
    cos_zen_gte_0 = cos_zenith > 0
    ghi_clear[cos_zen_gte_0] = (1098.0 * cos_zenith[cos_zen_gte_0] *
                                np.exp(-0.059/cos_zenith[cos_zen_gte_0]))

    df_out = pd.DataFrame(index=apparent_zenith.index,
                          data=ghi_clear,
                          columns=['ghi'])

    return df_out


def simplified_solis(apparent_elevation, aod700=0.1, precipitable_water=1.,
                     pressure=101325., dni_extra=1364.):
    """
    Calculate the clear sky GHI, DNI, and DHI according to the
    simplified Solis model.

    Reference [1]_ describes the accuracy of the model as being 15, 20,
    and 18 W/m^2 for the beam, global, and diffuse components. Reference
    [2]_ provides comparisons with other clear sky models.

    Parameters
    ----------
    apparent_elevation : numeric
        The apparent elevation of the sun above the horizon (deg).

    aod700 : numeric, default 0.1
        The aerosol optical depth at 700 nm (unitless).
        Algorithm derived for values between 0 and 0.45.

    precipitable_water : numeric, default 1.0
        The precipitable water of the atmosphere (cm).
        Algorithm derived for values between 0.2 and 10 cm.
        Values less than 0.2 will be assumed to be equal to 0.2.

    pressure : numeric, default 101325.0
        The atmospheric pressure (Pascals).
        Algorithm derived for altitudes between sea level and 7000 m,
        or 101325 and 41000 Pascals.

    dni_extra : numeric, default 1364.0
        Extraterrestrial irradiance. The units of ``dni_extra``
        determine the units of the output.

    Returns
    -------
    clearsky : DataFrame (if Series input) or dict of arrays
        DataFrame/dict contains the columns/keys
        ``'dhi', 'dni', 'ghi'``.

    References
    ----------
    .. [1] P. Ineichen, "A broadband simplified version of the
       Solis clear sky model," Solar Energy, 82, 758-762 (2008).

    .. [2] P. Ineichen, "Validation of models that estimate the clear
       sky global and beam solar irradiance," Solar Energy, 132,
       332-344 (2016).
    """

    p = pressure

    w = precipitable_water

    # algorithm fails for pw < 0.2
    w = np.maximum(w, 0.2)

    # this algorithm is reasonably fast already, but it could be made
    # faster by precalculating the powers of aod700, the log(p/p0), and
    # the log(w) instead of repeating the calculations as needed in each
    # function

    i0p = _calc_i0p(dni_extra, w, aod700, p)

    taub = _calc_taub(w, aod700, p)
    b = _calc_b(w, aod700)

    taug = _calc_taug(w, aod700, p)
    g = _calc_g(w, aod700)

    taud = _calc_taud(w, aod700, p)
    d = _calc_d(aod700, p)

    # this prevents the creation of nans at night instead of 0s
    # it's also friendly to scalar and series inputs
    sin_elev = np.maximum(1.e-30, np.sin(np.radians(apparent_elevation)))

    dni = i0p * np.exp(-taub/sin_elev**b)
    ghi = i0p * np.exp(-taug/sin_elev**g) * sin_elev
    dhi = i0p * np.exp(-taud/sin_elev**d)

    irrads = {}
    irrads['ghi'] = ghi
    irrads['dni'] = dni
    irrads['dhi'] = dhi

    if isinstance(dni, pd.Series):
        irrads = pd.DataFrame.from_dict(irrads)

    return irrads


def _calc_i0p(i0, w, aod700, p):
    """Calculate the "enhanced extraterrestrial irradiance"."""
    p0 = 101325.
    io0 = 1.08 * w**0.0051
    i01 = 0.97 * w**0.032
    i02 = 0.12 * w**0.56
    i0p = i0 * (i02*aod700**2 + i01*aod700 + io0 + 0.071*np.log(p/p0))

    return i0p


def _calc_taub(w, aod700, p):
    """Calculate the taub coefficient"""
    p0 = 101325.
    tb1 = 1.82 + 0.056*np.log(w) + 0.0071*np.log(w)**2
    tb0 = 0.33 + 0.045*np.log(w) + 0.0096*np.log(w)**2
    tbp = 0.0089*w + 0.13

    taub = tb1*aod700 + tb0 + tbp*np.log(p/p0)

    return taub


def _calc_b(w, aod700):
    """Calculate the b coefficient."""

    b1 = 0.00925*aod700**2 + 0.0148*aod700 - 0.0172
    b0 = -0.7565*aod700**2 + 0.5057*aod700 + 0.4557

    b = b1 * np.log(w) + b0

    return b


def _calc_taug(w, aod700, p):
    """Calculate the taug coefficient"""
    p0 = 101325.
    tg1 = 1.24 + 0.047*np.log(w) + 0.0061*np.log(w)**2
    tg0 = 0.27 + 0.043*np.log(w) + 0.0090*np.log(w)**2
    tgp = 0.0079*w + 0.1
    taug = tg1*aod700 + tg0 + tgp*np.log(p/p0)

    return taug


def _calc_g(w, aod700):
    """Calculate the g coefficient."""

    g = -0.0147*np.log(w) - 0.3079*aod700**2 + 0.2846*aod700 + 0.3798

    return g


def _calc_taud(w, aod700, p):
    """Calculate the taud coefficient."""

    # isscalar tests needed to ensure that the arrays will have the
    # right shape in the tds calculation.
    # there's probably a better way to do this.

    if np.isscalar(w) and np.isscalar(aod700):
        w = np.array([w])
        aod700 = np.array([aod700])
    elif np.isscalar(w):
        w = np.full_like(aod700, w)
    elif np.isscalar(aod700):
        aod700 = np.full_like(w, aod700)

    # set up nan-tolerant masks
    aod700_lt_0p05 = np.full_like(aod700, False, dtype='bool')
    np.less(aod700, 0.05, where=~np.isnan(aod700), out=aod700_lt_0p05)
    aod700_mask = np.array([aod700_lt_0p05, ~aod700_lt_0p05], dtype=int)

    # create tuples of coefficients for
    # aod700 < 0.05, aod700 >= 0.05
    td4 = 86*w - 13800, -0.21*w + 11.6
    td3 = -3.11*w + 79.4, 0.27*w - 20.7
    td2 = -0.23*w + 74.8, -0.134*w + 15.5
    td1 = 0.092*w - 8.86, 0.0554*w - 5.71
    td0 = 0.0042*w + 3.12, 0.0057*w + 2.94
    tdp = -0.83*(1+aod700)**(-17.2), -0.71*(1+aod700)**(-15.0)

    tds = (np.array([td0, td1, td2, td3, td4, tdp]) * aod700_mask).sum(axis=1)

    p0 = 101325.
    taud = (tds[4]*aod700**4 + tds[3]*aod700**3 + tds[2]*aod700**2 +
            tds[1]*aod700 + tds[0] + tds[5]*np.log(p/p0))

    # be polite about matching the output type to the input type(s)
    if len(taud) == 1:
        taud = taud[0]

    return taud


def _calc_d(aod700, p):
    """Calculate the d coefficient."""

    p0 = 101325.
    dp = 1/(18 + 152*aod700)
    d = -0.337*aod700**2 + 0.63*aod700 + 0.116 + dp*np.log(p/p0)

    return d


def _calc_stats(data, samples_per_window, sample_interval, H):
    """ Calculates statistics for each window, used by Reno-style clear
    sky detection functions. Does not return the line length statistic
    which is provided by _calc_windowed_stat and _line_length.

    Calculations are done on a sliding window defined by the Hankel matrix H.
    Columns in H define the indices for each window. Each window contains
    samples_per_window index values. The first window starts with index 0;
    the last window ends at the last index position in data.

    In the calculation of data_slope_nstd, a choice is made here where [1]_ is
    ambiguous. data_slope_nstd is the standard deviation of slopes divided by
    the mean GHI for each interval; see [1]_ Eq. 11. For intervals containing
    e.g. 10 values, there are 9 slope values in the standard deviation, and the
    mean is calculated using all 10 values. Eq. 11 in [1]_ is ambiguous if
    the mean should be calculated using 9 points (left ends of each slope)
    or all 10 points.

    Parameters
    ----------
    data : Series
    samples_per_window : int
        Number of data points in each window
    sample_interval : float
        Time in minutes in each sample interval
    H : 2D ndarray
        Hankel matrix defining the indices for each window.

    Returns
    -------
    data_mean : Series
        mean of data in each window
    data_max : Series
        maximum of data in each window
    data_slope_nstd : Series
        standard deviation of difference between data points in each window
    data_slope : Series
        difference between successive data points

    References
    ----------
    .. [1] Reno, M.J. and C.W. Hansen, "Identification of periods of clear
       sky irradiance in time series of GHI measurements" Renewable Energy,
       v90, p. 520-531, 2016.
    """

    data_mean = data.values[H].mean(axis=0)
    data_mean = _to_centered_series(data_mean, data.index, samples_per_window)
    data_max = data.values[H].max(axis=0)
    data_max = _to_centered_series(data_max, data.index, samples_per_window)
    # shift to get forward difference, .diff() is backward difference instead
    data_diff = data.diff().shift(-1)
    data_slope = data_diff / sample_interval
    data_slope_nstd = _slope_nstd_windowed(data_slope.values[:-1], data, H,
                                           samples_per_window, sample_interval)
    return data_mean, data_max, data_slope_nstd, data_slope


def _slope_nstd_windowed(slopes, data, H, samples_per_window, sample_interval):
    with np.errstate(divide='ignore', invalid='ignore'):
        nstd = slopes[H[:-1, ]].std(ddof=1, axis=0) \
            / data.values[H].mean(axis=0)
    return _to_centered_series(nstd, data.index, samples_per_window)


def _max_diff_windowed(data, H, samples_per_window):
    raw = np.diff(data)
    raw = np.abs(raw[H[:-1, ]]).max(axis=0)
    return _to_centered_series(raw, data.index, samples_per_window)


def _line_length_windowed(data, H, samples_per_window,
                          sample_interval):
    raw = np.sqrt(np.diff(data)**2. + sample_interval**2.)
    raw = np.sum(raw[H[:-1, ]], axis=0)
    return _to_centered_series(raw, data.index, samples_per_window)


def _to_centered_series(vals, idx, samples_per_window):
    vals = np.pad(vals, ((0, len(idx) - len(vals)),), mode='constant',
                  constant_values=np.nan)
    shift = samples_per_window // 2  # align = 'center' only
    return pd.Series(index=idx, data=vals).shift(shift)


def _clear_sample_index(clear_windows, samples_per_window, align, H):
    """
    Returns indices of clear samples in clear windows
    """
    # H contains indices for each window, e.g. indices for the first window
    # are in first column of H.
    # clear_windows contains one boolean for each window and is aligned
    # by 'align', default to center
    # shift clear_windows.index to be aligned left (e.g. first value in the
    # left-most position) to line up with the first column of H.

    # commented if/else block for future align='left', 'right' capability
    # if align == 'right':
    #     shift = 1 - samples_per_window
    # elif align == 'center':
    #     shift = - (samples_per_window // 2)
    # else:
    #     shift = 0
    shift = -(samples_per_window // 2)
    idx = clear_windows.shift(shift)
    # drop rows at the end corresponding to windows past the end of data
    idx = idx.drop(clear_windows.index[1 - samples_per_window:])
    idx = idx.astype(bool)  # shift changed type to object
    clear_samples = np.unique(H[:, idx])
    return clear_samples


def _clearsky_get_threshold(sample_interval):
    """
    Returns threshold values for kwargs in detect_clearsky. See
    Table 1 in [1].

    References
    ----------
    .. [1] Jordan, D.C. and C. Hansen, "Clear-sky detection for PV
       degradation analysis using multiple regression", Renewable Energy,
       v209, p. 393-400, 2023.
    """

    if (sample_interval < 1 or sample_interval > 30):
        raise ValueError("`infer_limits=True` can only be used for inputs \
                          with time step from 1 to 30 minutes")

    data_freq = np.array([1, 5, 15, 30])

    window_length = np.interp(sample_interval, data_freq, [50, 60, 90, 120])
    mean_diff = np.interp(sample_interval, data_freq, [75, 75, 75, 75])
    max_diff = np.interp(sample_interval, data_freq, [60, 65, 75, 90])
    lower_line_length = np.interp(sample_interval, data_freq, [-45,-45,-45,-45])
    upper_line_length = np.interp(sample_interval, data_freq, [80, 80, 80, 80])
    var_diff = np.interp(sample_interval, data_freq, [0.005, 0.01, 0.032, 0.07])
    slope_dev = np.interp(sample_interval, data_freq, [50, 60, 75, 96])

    return (window_length, mean_diff, max_diff, lower_line_length,
            upper_line_length, var_diff, slope_dev)


def detect_clearsky(measured, clearsky, times=None, infer_limits=False,
                    window_length=10, mean_diff=75, max_diff=75,
                    lower_line_length=-5, upper_line_length=10,
                    var_diff=0.005, slope_dev=8, max_iterations=20,
                    return_components=False):
    """
    Detects clear sky times using the algorithm developed by Reno
    and Hansen.

    The algorithm [1]_ was designed and
    validated for analyzing GHI time series. Jordan and Hansen [2]_ extended
    the algorithm to plane-of-array (POA) irradiance measurements.

    The algorithm [1]_ detects clear sky times by comparing statistics for a
    measured time series and an expected clearsky time series.
    Statistics are calculated using a sliding time window (e.g., 10
    minutes). An iterative algorithm identifies clear periods, uses the
    identified periods to estimate bias in the clearsky data, scales the
    clearsky data and repeats.

    Clear times are identified by meeting five criteria. Default values for
    these thresholds are appropriate for 10 minute windows of 1 minute
    GHI data. For data at longer intervals, it is recommended
    to set ``infer_limits=True`` to use the thresholds from [2]_.

    For POA data, ``clearsky`` must be on the same plane as ``measured``.

    Parameters
    ----------
    measured : array or Series
        Time series of measured GHI. [W/m2]
    clearsky : array or Series
        Time series of the expected clearsky GHI. [W/m2]
    times : DatetimeIndex, optional
        Times of measured and clearsky values. If not specified, the index of
        ``measured`` will be used.
    infer_limits : bool, default False
        If True, does not use passed in kwargs (or defaults), but instead
        interpolates these values from Table 1 in [2]_.
    window_length : int, default 10
        Length of sliding time window in minutes. Each window must contain at
        least three data points.
    mean_diff : float, default 75
        Threshold value for agreement between mean values of measured
        and clearsky in each interval, see Eq. 6 in [1]. [W/m2]
    max_diff : float, default 75
        Threshold value for agreement between maxima of measured and
        clearsky values in each interval, see Eq. 7 in [1]. [W/m2]
    lower_line_length : float, default -5
        Lower limit of line length criterion from Eq. 8 in [1].
    upper_line_length : float, default 10
        Upper limit of line length criterion from Eq. 8 in [1].
    var_diff : float, default 0.005
        Threshold value in Hz for the agreement between normalized
        standard deviations of rate of change in irradiance, see Eqs. 9
        through 11 in [1].
    slope_dev : float, default 8
        Threshold value for agreement between the largest magnitude of
        change in successive values, see Eqs. 12 through 14 in [1].
    max_iterations : int, default 20
        Maximum number of times to apply a different scaling factor to
        the clearsky and redetermine ``clear_samples``. Must be 1 or larger.
    return_components : bool, default False
        Controls if additional output should be returned. See below.

    Returns
    -------
    clear_samples : array or Series
        Boolean array or Series of whether or not the given time is
        clear. Return type is the same as the input type.

    components : dict, optional
        Dict of arrays of whether or not the given time window is clear
        for each condition. Only provided if ``return_components`` is True.

    alpha : scalar, optional
        Scaling factor applied to ``clearsky`` to obtain the
        detected ``clear_samples``. Only provided if ``return_components`` is
        True.

    Raises
    ------
    ValueError
        If ``measured`` is not a Series and times is not provided.
    ValueError
        If a window contains less than three data points.
    ValueError
        If the measured data is not sufficient to fill a window.
    NotImplementedError
        If timestamps are not equally spaced.

    References
    ----------
    .. [1] Reno, M.J. and C.W. Hansen, "Identification of periods of clear
       sky irradiance in time series of GHI measurements" Renewable Energy,
       v90, p. 520-531, 2016.
    .. [2] Jordan, D.C. and C. Hansen, "Clear-sky detection for PV
       degradation analysis using multiple regression", Renewable Energy,
       v209, p. 393-400, 2023. :doi:`10.1016/j.renene.2023.04.035`

    Notes
    -----
    Initial implementation in MATLAB by Matthew Reno. Modifications for
    computational efficiency by Joshua Patrick and Curtis Martin. Ported
    to Python by Will Holmgren, Tony Lorenzo, and Cliff Hansen.

    Differences from MATLAB version:

        * no support for unequal times
        * automatically determines sample_interval
        * requires a reference clear sky series instead calculating one
          from a user supplied location and UTCoffset
        * parameters are controllable via keyword arguments
        * option to return individual test components and clearsky scaling
          parameter
        * uses centered windows (Matlab function uses left-aligned windows)
    """

    if times is None:
        try:
            times = measured.index
        except AttributeError:
            raise ValueError("times is required when measured is not a Series")

    # be polite about returning the same type as was input
    ispandas = isinstance(measured, pd.Series)

    # for internal use, need a Series
    if not ispandas:
        meas = pd.Series(measured, index=times)
    else:
        meas = measured

    if not isinstance(clearsky, pd.Series):
        clear = pd.Series(clearsky, index=times)
    else:
        clear = clearsky

    sample_interval, samples_per_window = \
        tools._get_sample_intervals(times, window_length)

    # if infer_limits, find threshold values using the sample interval
    if infer_limits:
        (
            window_length,
            mean_diff,
            max_diff,
            lower_line_length,
            upper_line_length,
            var_diff,
            slope_dev,
        ) = _clearsky_get_threshold(sample_interval)

        # recalculate samples_per_window using returned window_length
        sample_interval, samples_per_window = tools._get_sample_intervals(
            times, window_length
        )

    if samples_per_window < 3:
        raise ValueError(
            f"Samples per window of {samples_per_window}"
            " found. Each window must contain at least 3 data"
            " points."
            f" Window length of {window_length} found. Increase"
            f" window length to {3 * sample_interval} or longer."
        )

    # check that we have enough data to produce a nonempty hankel matrix
    if len(times) < samples_per_window:
        raise ValueError(f"times has only {len(times)} entries, but it must \
                           have at least {samples_per_window} entries")

    # generate matrix of integers for creating windows with indexing
    H = hankel(np.arange(samples_per_window),
               np.arange(samples_per_window-1, len(times)))

    # calculate measurement statistics
    meas_mean, meas_max, meas_slope_nstd, meas_slope = _calc_stats(
        meas, samples_per_window, sample_interval, H)
    meas_line_length = _line_length_windowed(
        meas, H, samples_per_window, sample_interval)

    # calculate clear sky statistics
    clear_mean, clear_max, _, clear_slope = _calc_stats(
        clear, samples_per_window, sample_interval, H)

    # find a scaling factor for the clear sky time series that minimizes the
    # RMSE between the clear times identified in the measured data and the
    # scaled clear sky time series. Optimization to determine the scaling
    # factor considers all identified clear times, which is different from [1]
    # where the scaling factor was determined from clear times on days with
    # at least 50% of the day being identified as clear.
    alpha = 1
    for iteration in range(max_iterations):
        scaled_clear = alpha * clear
        clear_line_length = _line_length_windowed(
            scaled_clear, H, samples_per_window, sample_interval)

        line_diff = meas_line_length - clear_line_length
        slope_max_diff = _max_diff_windowed(
            meas - scaled_clear, H, samples_per_window)
        # evaluate comparison criteria
        c1 = np.abs(meas_mean - alpha*clear_mean) < mean_diff
        c2 = np.abs(meas_max - alpha*clear_max) < max_diff
        c3 = (line_diff > lower_line_length) & (line_diff < upper_line_length)
        c4 = meas_slope_nstd < var_diff
        c5 = slope_max_diff < slope_dev
        c6 = (clear_mean != 0) & ~np.isnan(clear_mean)
        clear_windows = c1 & c2 & c3 & c4 & c5 & c6

        # create array to return
        clear_samples = np.full_like(meas, False, dtype='bool')
        # find the samples contained in any window classified as clear
        idx = _clear_sample_index(clear_windows, samples_per_window, 'center',
                                  H)
        clear_samples[idx] = True

        # find a new alpha
        previous_alpha = alpha
        clear_meas = meas[clear_samples]
        clear_clear = clear[clear_samples]

        # Compute arg min of MSE between model and observations
        C = (clear_clear**2).sum()
        if not (pd.isna(C) or C == 0):  # safety check
            # only update alpha if C is strictly positive
            alpha = (clear_meas * clear_clear).sum() / C
        if round(alpha*10000) == round(previous_alpha*10000):
            break
    else:
        import warnings
        warnings.warn('rescaling failed to converge after %s iterations'
                      % max_iterations, RuntimeWarning)

    # be polite about returning the same type as was input
    if ispandas:
        clear_samples = pd.Series(clear_samples, index=times)

    if return_components:
        components = {}
        components['mean_diff_flag'] = c1
        components['max_diff_flag'] = c2
        components['line_length_flag'] = c3
        components['slope_nstd_flag'] = c4
        components['slope_max_flag'] = c5
        components['mean_nan_flag'] = c6
        components['windows'] = clear_windows

        components['mean_diff'] = np.abs(meas_mean - alpha * clear_mean)
        components['max_diff'] = np.abs(meas_max - alpha * clear_max)
        components['line_length'] = meas_line_length - clear_line_length
        components['slope_nstd'] = meas_slope_nstd
        components['slope_max'] = slope_max_diff

        return clear_samples, components, alpha
    else:
        return clear_samples


def bird(zenith, airmass_relative, aod380, aod500, precipitable_water,
         ozone=0.3, pressure=101325., dni_extra=1364., asymmetry=0.85,
         albedo=0.2):
    """
    Bird Simple Clear Sky Broadband Solar Radiation Model

    Based on NLR Excel implementation by Daryl R. Myers [1, 2].

    Bird and Hulstrom define the zenith as the "angle between a line to
    the sun and the local zenith". There is no distinction in the paper
    between solar zenith and apparent (or refracted) zenith, but the
    relative airmass is defined using the Kasten 1966 expression, which
    requires apparent zenith. Although the formulation for calculated
    zenith is never explicitly defined in the report, since the purpose
    was to compare existing clear sky models with "rigorous radiative
    transfer models" (RTM) it is possible that apparent zenith was
    obtained as output from the RTM. However, the implementation presented
    in PVLIB is tested against the NLR Excel implementation by Daryl
    Myers which uses an analytical expression for solar zenith instead
    of apparent zenith.

    Parameters
    ----------
    zenith : numeric
        Solar or apparent zenith angle in degrees - see note above
    airmass_relative : numeric
        Relative airmass
    aod380 : numeric
        Aerosol optical depth [cm] measured at 380[nm]
    aod500 : numeric
        Aerosol optical depth [cm] measured at 500[nm]
    precipitable_water : numeric
        Precipitable water [cm]
    ozone : numeric
        Atmospheric ozone [cm], defaults to 0.3[cm]
    pressure : numeric
        Ambient pressure [Pa], defaults to 101325[Pa]
    dni_extra : numeric
        Extraterrestrial radiation [W/m^2], defaults to 1364[W/m^2]
    asymmetry : numeric
        Asymmetry factor, defaults to 0.85
    albedo : numeric, default 0.2
        Ground surface albedo. [unitless]

    Returns
    -------
    clearsky : DataFrame (if Series input) or dict of arrays
        DataFrame/dict contains the columns/keys
        ``'dhi', 'dni', 'ghi', 'direct_horizontal'`` in  [W/m^2].

    See also
    --------
    pvlib.atmosphere.bird_hulstrom80_aod_bb
    pvlib.atmosphere.get_relative_airmass

    References
    ----------
    .. [1] R. E. Bird and R. L Hulstrom, "A Simplified Clear Sky model for
       Direct and Diffuse Insolation on Horizontal Surfaces" SERI Technical
       Report SERI/TR-642-761, Feb 1981. Solar Energy Research Institute,
       Golden, CO.

    .. [2] Daryl R. Myers, "Solar Radiation: Practical Modeling for Renewable
       Energy Applications", pp. 46-51 CRC Press (2013)

    .. [3] `Bird Clear Sky Model <http://www.nlr.gov/grid/solar-resource/
       clearsky.html>`_

    .. [4] SERI/TR-642-761 :doi:`10.2172/6510849`

    .. [5] `Error Reports <http://www.nlr.gov/grid/solar-resource/
       clearsky-error-reports.html>`_
    """
    etr = dni_extra  # extraradiation
    ze_rad = np.deg2rad(zenith)  # zenith in radians
    airmass = airmass_relative
    # Bird clear sky model
    am_press = atmosphere.get_absolute_airmass(airmass, pressure)
    t_rayleigh = (
        np.exp(-0.0903 * am_press ** 0.84 * (
            1.0 + am_press - am_press ** 1.01
        ))
    )
    am_o3 = ozone*airmass
    t_ozone = (
        1.0 - 0.1611 * am_o3 * (1.0 + 139.48 * am_o3) ** -0.3034 -
        0.002715 * am_o3 / (1.0 + 0.044 * am_o3 + 0.0003 * am_o3 ** 2.0)
    )
    t_gases = np.exp(-0.0127 * am_press ** 0.26)
    am_h2o = airmass * precipitable_water
    t_water = (
        1.0 - 2.4959 * am_h2o / (
            (1.0 + 79.034 * am_h2o) ** 0.6828 + 6.385 * am_h2o
        )
    )
    bird_huldstrom = atmosphere.bird_hulstrom80_aod_bb(aod380, aod500)
    t_aerosol = np.exp(
        -(bird_huldstrom ** 0.873) *
        (1.0 + bird_huldstrom - bird_huldstrom ** 0.7088) * airmass ** 0.9108
    )
    taa = 1.0 - 0.1 * (1.0 - airmass + airmass ** 1.06) * (1.0 - t_aerosol)
    rs = 0.0685 + (1.0 - asymmetry) * (1.0 - t_aerosol / taa)
    id_ = 0.9662 * etr * t_aerosol * t_water * t_gases * t_ozone * t_rayleigh
    ze_cos = np.where(zenith < 90, np.cos(ze_rad), 0.0)
    id_nh = id_ * ze_cos
    ias = (
        etr * ze_cos * 0.79 * t_ozone * t_gases * t_water * taa *
        (0.5 * (1.0 - t_rayleigh) + asymmetry * (1.0 - (t_aerosol / taa))) / (
            1.0 - airmass + airmass ** 1.02
        )
    )
    gh = (id_nh + ias) / (1.0 - albedo * rs)
    diffuse_horiz = gh - id_nh
    # TODO: be DRY, use decorator to wrap methods that need to return either
    # dict or DataFrame instead of repeating this boilerplate code
    irrads = {}
    irrads['direct_horizontal'] = id_nh
    irrads['ghi'] = gh
    irrads['dni'] = id_
    irrads['dhi'] = diffuse_horiz
    if isinstance(irrads['dni'], pd.Series):
        irrads = pd.DataFrame.from_dict(irrads)
    return irrads


def _rest2_optical_mass(zenith, a1, a2, a3, a4):
    """
    Relative optical mass of an atmospheric constituent, using the
    functional form and coefficients of Gueymard (2003) [1]_.

    References
    ----------
    .. [1] C. A. Gueymard, "Direct solar transmittance and irradiance
       predictions with broadband models. Part I: detailed theoretical
       performance assessment," Solar Energy, 74(5), 355-379, 2003.
       :doi:`10.1016/S0038-092X(03)00195-6`
    """
    return 1. / (tools.cosd(zenith) + a1 * zenith**a2 / (a3 - zenith)**a4)


def rest2(apparent_zenith, angstrom_alpha1, angstrom_alpha2, angstrom_beta,
          precipitable_water, ozone=0.3, nitrogen_dioxide=0.0002,
          pressure=101325., albedo=0.2, dni_extra=1366.1):
    r"""
    Calculate clear-sky GHI, DNI, and DHI using the REST2 model.

    REST2 (Reference Evaluation of Solar Transmittance, 2 bands) [1]_ is a
    two-band clear-sky model that uses parameterized transmittances for
    Rayleigh scattering, uniformly mixed gases, ozone, nitrogen dioxide,
    water vapor, and aerosols. Band 1 spans 0.29--0.70 µm (UV and visible)
    and band 2 spans 0.70--4 µm (near infrared). REST2 has been found to be
    among the most accurate clear-sky models when good aerosol and water
    vapor inputs are available [2]_.

    This function implements version 5 of the model, as described in [1]_.

    Parameters
    ----------
    apparent_zenith : numeric
        Refraction-corrected solar zenith angle, see
        :term:`apparent_zenith`. [°]
    angstrom_alpha1 : numeric
        Ångström wavelength exponent for band 1 (0.29--0.70 µm). Valid
        range is 0--2.5. [unitless]
    angstrom_alpha2 : numeric
        Ångström wavelength exponent for band 2 (0.70--4 µm). Valid range is
        0--2.5. Use the same value as ``angstrom_alpha1`` if only a single
        Ångström exponent is available. [unitless]
    angstrom_beta : numeric
        Ångström turbidity coefficient, i.e., the aerosol optical depth at
        1 µm. Valid range is 0--1.1. See notes. [unitless]
    precipitable_water : numeric
        Total precipitable water, see :term:`precipitable_water`. Valid
        range is 0--10 cm. [cm]
    ozone : numeric, default 0.3
        Reduced vertical pathlength of ozone. Valid range is 0--0.6 atm-cm.
        [atm-cm]
    nitrogen_dioxide : numeric, default 0.0002
        Reduced vertical pathlength of nitrogen dioxide. The default value is
        typical of unpolluted conditions. Valid range is 0--0.03 atm-cm.
        [atm-cm]
    pressure : numeric, default 101325.0
        Surface atmospheric pressure, see :term:`pressure`. [Pa]
    albedo : numeric, default 0.2
        Ground albedo, see :term:`albedo`. [unitless]
    dni_extra : numeric, default 1366.1
        Extraterrestrial normal irradiance, see :term:`dni_extra`. The
        default is the solar constant used in [1]_. [Wm⁻²]

    Returns
    -------
    clearsky : DataFrame (if Series input) or dict of arrays
        DataFrame/dict contains the columns/keys ``'ghi', 'dni', 'dhi'``.
        [Wm⁻²]

    See Also
    --------
    pvlib.clearsky.bird
    pvlib.atmosphere.angstrom_aod_at_lambda
    pvlib.iotools.get_merra2

    Notes
    -----
    The aerosol optical depth at wavelength :math:`\lambda` (µm) follows
    Ångström's law with a different exponent in each band:
    :math:`\tau_a(\lambda) = \beta_i \lambda^{-\alpha_i}`, where
    :math:`\beta_2` is ``angstrom_beta`` and
    :math:`\beta_1 = \beta_2 \cdot 0.7^{\alpha_1 - \alpha_2}` so that the
    two laws agree at 0.7 µm [1]_. ``angstrom_beta`` can be calculated from
    the aerosol optical depth at another wavelength with
    :py:func:`pvlib.atmosphere.angstrom_aod_at_lambda` and
    ``lambda1=1000``, as in the example below.

    The relative optical masses of each atmospheric constituent are
    calculated with the functions of [3]_, which use the apparent solar
    zenith angle. Irradiance is zero for apparent zenith angles of 90° or
    more.

    Band 1 and band 2 receive fixed fractions of ``dni_extra``,
    635.4/1366.1 and 709.7/1366.1 respectively [1]_. The aerosol
    single-scattering albedo is fixed at the values recommended in [1]_:
    0.92 in band 1 and 0.84 in band 2.

    Inputs outside the valid ranges given above may produce unphysical
    results; they are not clipped.

    References
    ----------
    .. [1] C. A. Gueymard, "REST2: High-performance solar radiation model for
       cloudless-sky irradiance, illuminance, and photosynthetically active
       radiation -- Validation with a benchmark dataset," Solar Energy,
       82(3), 272-285, 2008. :doi:`10.1016/j.solener.2007.04.008`
    .. [2] X. Sun, J. M. Bright, C. A. Gueymard, B. Acord, P. Wang, and
       N. A. Engerer, "Worldwide performance assessment of 75 global
       clear-sky irradiance models using Principal Component Analysis,"
       Renewable and Sustainable Energy Reviews, 111, 550-570, 2019.
       :doi:`10.1016/j.rser.2019.04.006`
    .. [3] C. A. Gueymard, "Direct solar transmittance and irradiance
       predictions with broadband models. Part I: detailed theoretical
       performance assessment," Solar Energy, 74(5), 355-379, 2003.
       :doi:`10.1016/S0038-092X(03)00195-6`

    Examples
    --------
    >>> from pvlib import atmosphere, clearsky
    >>> beta = atmosphere.angstrom_aod_at_lambda(0.15, 550, alpha=1.3,
    ...                                          lambda1=1000)
    >>> out = clearsky.rest2(30, 1.3, 1.3, beta, precipitable_water=1.5)
    >>> round(float(out['ghi']), 1)
    921.7
    """
    # night (zenith >= 90) is set to zero at the end; limit the zenith here
    # so the optical masses stay finite. NaN passes through.
    z = np.minimum(apparent_zenith, 90.)
    cos_zenith = tools.cosd(z)

    alpha1 = angstrom_alpha1
    alpha2 = angstrom_alpha2
    w = precipitable_water
    uo = ozone
    un = nitrogen_dioxide

    # relative optical masses [3], Table A.1
    m_r = _rest2_optical_mass(z, 0.48353, 0.095846, 96.741, 1.754)
    m_o = _rest2_optical_mass(z, 1.0651, 0.6379, 101.8, 2.2694)
    m_w = _rest2_optical_mass(z, 0.10648, 0.11423, 93.781, 1.9203)
    m_a = _rest2_optical_mass(z, 0.16851, 0.18198, 95.318, 1.9542)
    # pressure-corrected Rayleigh optical mass
    m_rp = m_r * pressure / 101325.
    # diffuse transmittances use a fixed optical mass of 1.66
    m_d = 1.66

    # Rayleigh scattering
    t_r1 = ((1 + 1.8169 * m_rp - 0.033454 * m_rp**2)
            / (1 + 2.063 * m_rp + 0.31978 * m_rp**2))
    t_r2 = (1 - 0.010394 * m_rp) / (1 - 0.00011042 * m_rp**2)

    # uniformly mixed gases
    t_g1 = ((1 + 0.95885 * m_rp + 0.012871 * m_rp**2)
            / (1 + 0.96321 * m_rp + 0.015455 * m_rp**2))
    t_g2 = ((1 + 0.27284 * m_rp - 0.00063699 * m_rp**2)
            / (1 + 0.30306 * m_rp))

    # ozone (band 1 only)
    f1 = uo * (10.979 - 8.5421 * uo) / (1 + 2.0115 * uo + 40.189 * uo**2)
    f2 = uo * (-0.027589 - 0.005138 * uo) / (1 - 2.4857 * uo + 13.942 * uo**2)
    f3 = uo * (10.995 - 5.5001 * uo) / (1 + 1.6784 * uo + 42.406 * uo**2)
    t_o1 = (1 + f1 * m_o + f2 * m_o**2) / (1 + f3 * m_o)

    # nitrogen dioxide (band 1 only), using the water vapor optical mass
    g1 = (0.17499 + 41.654 * un - 2146.4 * un**2) / (1 + 22295. * un**2)
    g2 = un * (-1.2134 + 59.324 * un) / (1 + 8847.8 * un**2)
    g3 = (0.17499 + 61.658 * un + 9196.4 * un**2) / (1 + 74109. * un**2)

    def _t_n1(m):
        return np.minimum(1, (1 + g1 * m + g2 * m**2) / (1 + g3 * m))

    # water vapor
    h1 = w * (0.065445 + 0.00029901 * w) / (1 + 1.2728 * w)
    h2 = w * (0.065687 + 0.0013218 * w) / (1 + 1.2008 * w)
    c1 = (w * (19.566 - 1.6506 * w + 1.0672 * w**2)
          / (1 + 5.4248 * w + 1.6005 * w**2))
    c2 = (w * (0.50158 - 0.14732 * w + 0.047584 * w**2)
          / (1 + 1.1811 * w + 1.0699 * w**2))
    c3 = (w * (21.286 - 0.39232 * w + 1.2692 * w**2)
          / (1 + 4.8318 * w + 1.412 * w**2))
    c4 = (w * (0.70992 - 0.23155 * w + 0.096514 * w**2)
          / (1 + 0.44907 * w + 0.75425 * w**2))

    def _t_w1(m):
        return (1 + h1 * m) / (1 + h2 * m)

    def _t_w2(m):
        return (1 + c1 * m + c2 * m**2) / (1 + c3 * m + c4 * m**2)

    # aerosols: Angstrom turbidity per band, continuous at 0.7 um
    beta2 = angstrom_beta
    beta1 = beta2 * 0.7**(alpha1 - alpha2)
    # effective aerosol wavelengths [um]
    ua1 = np.log(1 + m_a * beta1)
    d0 = 0.57664 - 0.024743 * alpha1
    d1 = (0.093942 - 0.2269 * alpha1 + 0.12848 * alpha1**2) / (
        1 + 0.6418 * alpha1)
    d2 = (-0.093819 + 0.36668 * alpha1 - 0.12775 * alpha1**2) / (
        1 - 0.11651 * alpha1)
    d3 = alpha1 * (0.15232 - 0.087214 * alpha1 + 0.012664 * alpha1**2) / (
        1 - 0.90454 * alpha1 + 0.26167 * alpha1**2)
    lambda1 = (d0 + d1 * ua1 + d2 * ua1**2) / (1 + d3 * ua1**2)

    ua2 = np.log(1 + m_a * beta2)
    e0 = (1.183 - 0.022989 * alpha2 + 0.020829 * alpha2**2) / (
        1 + 0.11133 * alpha2)
    e1 = (-0.50003 - 0.18329 * alpha2 + 0.23835 * alpha2**2) / (
        1 + 1.6756 * alpha2)
    e2 = (-0.50001 + 1.1414 * alpha2 + 0.0083589 * alpha2**2) / (
        1 + 11.168 * alpha2)
    e3 = (-0.70003 - 0.73587 * alpha2 + 0.51509 * alpha2**2) / (
        1 + 4.7665 * alpha2)
    lambda2 = (e0 + e1 * ua2 + e2 * ua2**2) / (1 + e3 * ua2)

    # aerosol optical depths and transmittances. Single-scattering albedo
    # is 0.92 in band 1 and 0.84 in band 2 [1]
    tau_a1 = beta1 * lambda1**(-alpha1)
    tau_a2 = beta2 * lambda2**(-alpha2)
    t_a1 = np.exp(-m_a * tau_a1)
    t_a2 = np.exp(-m_a * tau_a2)
    t_as1 = np.exp(-m_a * 0.92 * tau_a1)
    t_as2 = np.exp(-m_a * 0.84 * tau_a2)

    # extraterrestrial irradiance in each band
    e0n1 = dni_extra * 635.4 / 1366.1
    e0n2 = dni_extra * 709.7 / 1366.1

    # direct normal irradiance
    dni1 = e0n1 * t_r1 * t_g1 * t_o1 * _t_n1(m_w) * _t_w1(m_w) * t_a1
    dni2 = e0n2 * t_r2 * t_g2 * _t_w2(m_w) * t_a2

    # forward scattering fractions for Rayleigh and aerosols
    b_r1 = 0.5 * (0.89013 - 0.0049558 * m_r + 0.000045721 * m_r**2)
    b_r2 = 0.5
    b_a = 1 - np.exp(-0.6931 - 1.8326 * cos_zenith)

    # aerosol scattering correction factors
    k0 = (3.715 + 0.368 * m_a + 0.036294 * m_a**2) / (1 + 0.0009391 * m_a**2)
    k1 = (-0.164 - 0.72567 * m_a + 0.20701 * m_a**2) / (
        1 + 0.0019012 * m_a**2)
    k2 = (-0.052288 + 0.31902 * m_a + 0.17871 * m_a**2) / (
        1 + 0.0069592 * m_a**2)
    f_1 = (k0 + k1 * tau_a1) / (1 + k2 * tau_a1)
    j0 = (3.4352 + 0.65267 * m_a + 0.00034328 * m_a**2) / (
        1 + 0.034388 * m_a**1.5)
    j1 = (1.231 - 1.63853 * m_a + 0.20667 * m_a**2) / (
        1 + 0.1451 * m_a**1.5)
    j2 = (0.8889 - 0.55063 * m_a + 0.50152 * m_a**2) / (
        1 + 0.14865 * m_a**1.5)
    f_2 = (j0 + j1 * tau_a2) / (1 + j2 * tau_a2)

    # diffuse irradiance on a perfectly absorbing ground
    dhi1 = e0n1 * cos_zenith * t_o1 * t_g1 * _t_n1(m_d) * _t_w1(m_d) * (
        b_r1 * (1 - t_r1) * t_a1**0.25
        + b_a * f_1 * t_r1 * (1 - t_as1**0.25))
    dhi2 = e0n2 * cos_zenith * t_g2 * _t_w2(m_d) * (
        b_r2 * (1 - t_r2) * t_a2**0.25
        + b_a * f_2 * t_r2 * (1 - t_as2**0.25))

    # sky albedo, for multiple reflections between ground and atmosphere
    rho_s1 = (0.13363 + 0.00077358 * alpha1 + beta1 * (
        0.37567 + 0.22946 * alpha1) / (1 - 0.10832 * alpha1)) / (
        1 + beta1 * (0.84057 + 0.68683 * alpha1) / (1 - 0.08158 * alpha1))
    rho_s2 = (0.010191 + 0.00085547 * alpha2 + beta2 * (
        0.14618 + 0.062758 * alpha2) / (1 - 0.19402 * alpha2)) / (
        1 + beta2 * (0.58101 + 0.17426 * alpha2) / (1 - 0.17586 * alpha2))
    dhi1 = dhi1 + albedo * rho_s1 * (dni1 * cos_zenith + dhi1) / (
        1 - albedo * rho_s1)
    dhi2 = dhi2 + albedo * rho_s2 * (dni2 * cos_zenith + dhi2) / (
        1 - albedo * rho_s2)

    # zero at night, NaN where apparent_zenith is NaN
    day = 1. - np.greater_equal(apparent_zenith, 90)
    dni = (dni1 + dni2) * day
    dhi = (dhi1 + dhi2) * day
    ghi = dni * cos_zenith + dhi

    irrads = {'ghi': ghi, 'dni': dni, 'dhi': dhi}
    if isinstance(dni, pd.Series):
        irrads = pd.DataFrame.from_dict(irrads)
    return irrads
