"""
The ``response`` module in the ``spectrum`` package provides functions for
spectral response and quantum efficiency calculations.
"""
from pvlib.tools import normalize_max2one
import numpy as np
import pandas as pd
import scipy.constants
from scipy.interpolate import make_interp_spline


_PLANCK_BY_LIGHT_SPEED_OVER_ELEMENTAL_CHARGE_BY_BILLION = (
    scipy.constants.speed_of_light
    * scipy.constants.Planck
    / scipy.constants.elementary_charge
    * 1e9
)


def _positional(wavelength):
    # Drop any labels so that pandas does not align on the index.
    return wavelength if np.ndim(wavelength) == 0 else np.asarray(wavelength)


def _multiply_along_wavelength(values, wavelength):
    # A DataFrame holds one spectrum per column, so wavelength runs along the
    # rows. Plain ``*`` would align a 1-D operand with the columns instead.
    # Wavelengths are used by position: a labeled Series is not aligned to
    # the index of the DataFrame.
    if isinstance(values, pd.DataFrame):
        return values.mul(_positional(wavelength), axis=0)
    return values * wavelength


def _divide_along_wavelength(values, wavelength):
    if isinstance(values, pd.DataFrame):
        return values.div(_positional(wavelength), axis=0)
    return values / wavelength


def get_example_spectral_response(wavelength=None):
    '''
    Generate a generic smooth spectral response (SR) for tests and experiments.

    Parameters
    ----------
    wavelength: 1-D sequence of numeric, optional
        Wavelengths at which spectral response values are generated.
        By default ``wavelength`` is from 280 to 1200 in 5 nm intervals. [nm]

    Returns
    -------
    spectral_response : pandas.Series
        The relative spectral response indexed by ``wavelength`` in nm. [-]

    Notes
    -----
    This spectral response is based on measurements taken on a c-Si cell.
    A small number of points near the measured curve are used to define
    a cubic spline having no undue oscillations, as shown in [1]_.  The spline
    can be interpolated at arbitrary wavelengths to produce a continuous,
    smooth curve , which makes it suitable for experimenting with spectral
    data of different resolutions.

    References
    ----------
    .. [1] Driesse, Anton, and Stein, Joshua. "Global Normal Spectral
       Irradiance in Albuquerque: a One-Year Open Dataset for PV Research".
       United States 2020. :doi:`10.2172/1814068`.
    '''
    # Contributed by Anton Driesse (@adriesse), PV Performance Labs. Aug. 2022

    SR_DATA = np.array([[290, 0.00],
                        [350, 0.27],
                        [400, 0.37],
                        [500, 0.52],
                        [650, 0.71],
                        [800, 0.88],
                        [900, 0.97],
                        [950, 1.00],
                        [1000, 0.93],
                        [1050, 0.58],
                        [1100, 0.21],
                        [1150, 0.05],
                        [1190, 0.00]]).transpose()

    if wavelength is None:
        resolution = 5.0
        wavelength = np.arange(280, 1200 + resolution, resolution)
    x = SR_DATA[0]
    y = SR_DATA[1]
    spline = make_interp_spline(x, y, k=3)

    values = spline(wavelength)
    values[(wavelength < x[0]) | (wavelength > x[-1])] = 0.0

    sr = pd.Series(data=values, index=wavelength)
    sr.index.name = 'wavelength'
    sr.name = 'spectral_response'

    return sr


def sr_to_qe(sr, wavelength=None, normalize=False):
    """
    Convert spectral responsivities to quantum efficiencies.
    If ``wavelength`` is not provided, the spectral responsivity ``sr`` must be
    a :py:class:`pandas.Series` or :py:class:`pandas.DataFrame`, with the
    wavelengths in the index.

    Provide wavelengths in nanometers, [nm].

    Conversion is described in [1]_.

    .. versionadded:: 0.11.0

    Parameters
    ----------
    sr : scalar, numpy.ndarray, pandas.Series or pandas.DataFrame
        Spectral response, [A/W].
        If pandas subtype and ``wavelength`` is not provided, index must be
        the wavelength in nanometers, [nm].
        A ``DataFrame`` holds one spectrum per column, with wavelengths along
        the rows. A 2D ``numpy.ndarray`` holds one spectrum per row, with
        wavelengths along the last axis.

    wavelength : scalar, 1D array-like, optional
        Points where spectral response is measured, in nanometers, [nm].
        Must be a scalar or have one value per wavelength of ``sr``: the
        length of the last axis for a ``numpy.ndarray`` or of the rows for a
        ``DataFrame``. Values are matched to ``DataFrame`` rows by position,
        not by index label, even if ``wavelength`` is a ``pandas.Series``.

    normalize : bool, default False
        If True, the quantum efficiency is normalized so that the maximum value
        is 1.
        For ``pandas.DataFrame``, normalization is done for each column.
        For 2D arrays, normalization is done for each sub-array.

    Returns
    -------
    quantum_efficiency : same type as ``sr``
        Quantum efficiency, in the interval [0, 1].

    Notes
    -----
    - If ``sr`` is of type ``pandas.Series`` or ``pandas.DataFrame``,
      column names will remain unchanged in the returned object.
    - If ``wavelength`` is provided it will be used independently of the
      datatype of ``sr``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from pvlib import spectrum
    >>> wavelengths = np.array([350, 550, 750])
    >>> spectral_response = np.array([0.25, 0.40, 0.57])
    >>> quantum_efficiency = spectrum.sr_to_qe(spectral_response, wavelengths)
    >>> print(quantum_efficiency)
    array([0.88560142, 0.90170326, 0.94227991])

    >>> spectral_response_series = pd.Series(spectral_response, index=wavelengths, name="dataset")
    >>> qe = spectrum.sr_to_qe(spectral_response_series)
    >>> print(qe)
    350    0.885601
    550    0.901703
    750    0.942280
    Name: dataset, dtype: float64

    >>> qe = spectrum.sr_to_qe(spectral_response_series, normalize=True)
    >>> print(qe)
    350    0.939850
    550    0.956938
    750    1.000000
    Name: dataset, dtype: float64

    References
    ----------
    .. [1] “Spectral Response,” PV Performance Modeling Collaborative (PVPMC).
        https://pvpmc.sandia.gov/modeling-guide/2-dc-module-iv/effective-irradiance/spectral-response/
    .. [2] “Spectral Response | PVEducation,” www.pveducation.org.
        https://www.pveducation.org/pvcdrom/solar-cell-operation/spectral-response

    See Also
    --------
    pvlib.spectrum.qe_to_sr
    """  # noqa: E501
    if wavelength is None:
        if hasattr(sr, "index"):  # true for pandas objects
            # use reference to index values instead of index alone so
            # sr / wavelength returns a series with the same name
            wavelength = sr.index.array
        else:
            raise TypeError(
                "'sr' must have an '.index' attribute"
                + " or 'wavelength' must be provided"
            )
    quantum_efficiency = (
        _divide_along_wavelength(sr, wavelength)
        * _PLANCK_BY_LIGHT_SPEED_OVER_ELEMENTAL_CHARGE_BY_BILLION
    )

    if normalize:
        quantum_efficiency = normalize_max2one(quantum_efficiency)

    return quantum_efficiency


def qe_to_sr(qe, wavelength=None, normalize=False):
    """
    Convert quantum efficiencies to spectral responsivities.
    If ``wavelength`` is not provided, the quantum efficiency ``qe`` must be
    a :py:class:`pandas.Series` or :py:class:`pandas.DataFrame`, with the
    wavelengths in the index.

    Provide wavelengths in nanometers, [nm].

    Conversion is described in [1]_.

    .. versionadded:: 0.11.0

    Parameters
    ----------
    qe : scalar, numpy.ndarray, pandas.Series or pandas.DataFrame
        Quantum efficiency.
        If pandas subtype and ``wavelength`` is not provided, index must be
        the wavelength in nanometers, [nm].
        A ``DataFrame`` holds one spectrum per column, with wavelengths along
        the rows. A 2D ``numpy.ndarray`` holds one spectrum per row, with
        wavelengths along the last axis.

    wavelength : scalar, 1D array-like, optional
        Points where quantum efficiency is measured, in nanometers, [nm].
        Must be a scalar or have one value per wavelength of ``qe``: the
        length of the last axis for a ``numpy.ndarray`` or of the rows for a
        ``DataFrame``. Values are matched to ``DataFrame`` rows by position,
        not by index label, even if ``wavelength`` is a ``pandas.Series``.

    normalize : bool, default False
        If True, the spectral response is normalized so that the maximum value
        is 1.
        For ``pandas.DataFrame``, normalization is done for each column.
        For 2D arrays, normalization is done for each sub-array.

    Returns
    -------
    spectral_response : same type as ``qe``
        Spectral response, [A/W].

    Notes
    -----
    - If ``qe`` is of type ``pandas.Series`` or ``pandas.DataFrame``,
      column names will remain unchanged in the returned object.
    - If ``wavelength`` is provided it will be used independently of the
      datatype of ``qe``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from pvlib import spectrum
    >>> wavelengths = np.array([350, 550, 750])
    >>> quantum_efficiency = np.array([0.86, 0.90, 0.94])
    >>> spectral_response = spectrum.qe_to_sr(quantum_efficiency, wavelengths)
    >>> print(spectral_response)
    array([0.24277287, 0.39924442, 0.56862085])

    >>> quantum_efficiency_series = pd.Series(quantum_efficiency, index=wavelengths, name="dataset")
    >>> sr = spectrum.qe_to_sr(quantum_efficiency_series)
    >>> print(sr)
    350    0.242773
    550    0.399244
    750    0.568621
    Name: dataset, dtype: float64

    >>> sr = spectrum.qe_to_sr(quantum_efficiency_series, normalize=True)
    >>> print(sr)
    350    0.426950
    550    0.702128
    750    1.000000
    Name: dataset, dtype: float64

    References
    ----------
    .. [1] “Spectral Response,” PV Performance Modeling Collaborative (PVPMC).
        https://pvpmc.sandia.gov/modeling-guide/2-dc-module-iv/effective-irradiance/spectral-response/
    .. [2] “Spectral Response | PVEducation,” www.pveducation.org.
        https://www.pveducation.org/pvcdrom/solar-cell-operation/spectral-response

    See Also
    --------
    pvlib.spectrum.sr_to_qe
    """  # noqa: E501
    if wavelength is None:
        if hasattr(qe, "index"):  # true for pandas objects
            # use reference to index values instead of index alone so
            # sr / wavelength returns a series with the same name
            wavelength = qe.index.array
        else:
            raise TypeError(
                "'qe' must have an '.index' attribute"
                + " or 'wavelength' must be provided"
            )
    spectral_responsivity = (
        _multiply_along_wavelength(qe, wavelength)
        / _PLANCK_BY_LIGHT_SPEED_OVER_ELEMENTAL_CHARGE_BY_BILLION
    )

    if normalize:
        spectral_responsivity = normalize_max2one(spectral_responsivity)

    return spectral_responsivity
