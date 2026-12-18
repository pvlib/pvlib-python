"""
Reverse transposition with GTI-DIRINT
=====================================

Estimating GHI, DNI and DHI from plane-of-array irradiance, and where the
method has difficulty.
"""

# %%
#
# Introduction
# ------------
# :py:func:`pvlib.irradiance.gti_dirint` implements the GTI-DIRINT model
# [1]_, which estimates GHI, DNI and DHI from global tilted irradiance (GTI),
# also called plane-of-array (POA) global irradiance. It adapts the DIRINT
# decomposition model [2]_ and uses one of two methods, depending on the
# angle of incidence (AOI) of beam irradiance on the tilted plane:
#
# * AOI < 90°: the clearness index is calculated from GTI and the AOI, and
#   DIRINT gives DNI and DHI. These are transposed back to the tilted plane
#   with the Perez model, and the GTI used as input is adjusted until the
#   modeled GTI is within 1 W/m² of the measured GTI, or for at most 30
#   iterations (Section 2.1 of [1]_).
# * AOI ≥ 90°: the plane receives no beam irradiance. DIRINT estimates DNI
#   from the average zenith-independent clearness index (Kt′) of the same
#   morning or afternoon, taken at times when AOI is between 65° and 80°.
#   DHI then follows from assuming that GTI is isotropic sky diffuse plus
#   ground-reflected irradiance (Section 2.2 of [1]_).
#
# The :py:func:`~pvlib.irradiance.gti_dirint` documentation warns that
# performance is poor when AOI is greater than about 80° and POA irradiance
# is greater than about 200 W/m².
#
# This example uses the same weather data and array orientation as
# :ref:`sphx_glr_gallery_irradiance-transposition_plot_rtranpose_year.py`,
# which demonstrates a different reverse transposition method,
# :py:func:`pvlib.irradiance.ghi_from_poa_driesse_2024`.
#
# References
# ----------
# .. [1] B. Marion, A model for deriving the direct normal and
#        diffuse horizontal irradiance from the global tilted
#        irradiance, Solar Energy 122, 1037-1046.
#        :doi:`10.1016/j.solener.2015.10.024`
#
# .. [2] R. Perez, P. Ineichen, E. Maxwell, R. Seals and A. Zelenka,
#        (1992). "Dynamic Global-to-Direct Irradiance Conversion Models".
#        ASHRAE Transactions-Research Series, pp. 354-369

import os
import time
import warnings

import numpy as np
import pandas as pd

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

import pvlib
from pvlib import iotools, location
from pvlib.atmosphere import get_absolute_airmass, get_relative_airmass
from pvlib.irradiance import (aoi,
                              get_extra_radiation,
                              get_total_irradiance,
                              gti_dirint,
                              )

# %%
#
# Read a TMY3 file containing weather data, shift the timestamps to the
# middle of the hour and calculate sun positions.
#

PVLIB_DIR = pvlib.__path__[0]
DATA_FILE = os.path.join(PVLIB_DIR, 'data', '723170TYA.CSV')

tmy, metadata = iotools.read_tmy3(DATA_FILE, coerce_year=1990,
                                  map_variables=True)

df = tmy[['ghi', 'dni', 'dhi']].copy()
df.index = df.index - pd.Timedelta(minutes=30)

loc = location.Location.from_tmy(metadata)
solpos = loc.get_solarposition(df.index)

# %%
#
# Calculate POA global irradiance on an array tilted 30 degrees and oriented
# 30 degrees east of south (forward transposition).
#
# To isolate the errors of the reverse step, use the same transposition
# inputs that :py:func:`~pvlib.irradiance.gti_dirint` uses internally: the
# Perez model, extraterrestrial irradiance from a solar constant of
# 1370 W/m², and Kasten (1966) air mass at the default pressure of
# 101325 Pa. ``gti_dirint`` expects the true (not refraction-corrected) solar
# zenith angle, so use it in both directions.
#

TILT = 30
ORIENT = 150
ALBEDO = 0.25


def transpose(irradiance, solpos):
    """POA global irradiance and AOI, with gti_dirint's Perez inputs."""
    dni_extra = get_extra_radiation(irradiance.index, solar_constant=1370,
                                    method='spencer')
    airmass = get_absolute_airmass(
        get_relative_airmass(solpos['zenith'], model='kasten1966'))
    total_irrad = get_total_irradiance(TILT, ORIENT,
                                       solpos['zenith'], solpos['azimuth'],
                                       irradiance['dni'], irradiance['ghi'],
                                       irradiance['dhi'],
                                       dni_extra=dni_extra, airmass=airmass,
                                       albedo=ALBEDO, model='perez')
    angle = aoi(TILT, ORIENT, solpos['zenith'], solpos['azimuth'])
    return total_irrad['poa_global'], angle


df['poa_global'], df['aoi'] = transpose(df, solpos)

# %%
#
# Now estimate GHI, DNI and DHI from POA global. ``gti_dirint`` is fast
# enough to process the whole year, and it needs a continuous time series:
# DIRINT uses changes in Kt′ between neighboring hours, and each hour with
# AOI ≥ 90° uses Kt′ from other hours of the same morning or afternoon.
#
# ``gti_dirint`` warns about times where the iteration does not converge.
# The count includes night and twilight hours, when the sun is below the
# horizon but AOI is less than 90°. Here we print only the count.
#


def run_gti_dirint(poa_global, angle, solpos):
    """Run gti_dirint, printing only the count from its convergence
    warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        estimate = gti_dirint(poa_global, angle,
                              solpos['zenith'], solpos['azimuth'],
                              poa_global.index, TILT, ORIENT, albedo=ALBEDO)
    for warning in caught:
        message = str(warning.message)
        if 'failed to converge' in message:
            print(message.splitlines()[0].replace(' best_diff:', ''))
    return estimate


start = time.process_time()
estimate = run_gti_dirint(df['poa_global'], df['aoi'], solpos)
finish = time.process_time()

print('Elapsed time for gti_dirint: %.1f s' % (finish - start))

# %%
#
# Compare the estimates with the original values, grouped into three AOI
# regions: below 80°, between 80° and 90° where the documentation warns of
# poor performance, and 90° or more where ``gti_dirint`` uses its alternate
# method.
#
# Only daytime hours with solar zenith below 85° are included. With hourly
# data, the sun position at mid-hour represents the first and last hours of
# the day poorly, and ``gti_dirint`` returns NaN when the sun is below the
# horizon.
#

REGION_LABELS = ['AOI < 80°', '80° ≤ AOI < 90°', 'AOI ≥ 90°']
REGION_COLORS = {'80° ≤ AOI < 90°': 'C1', 'AOI ≥ 90°': 'C4'}
REGION_ALPHA = 0.07


def aoi_region(angle):
    return pd.cut(angle, [0, 80, 90, 180], right=False, labels=REGION_LABELS)


def region_patches():
    """Legend entries for the shaded regions, outlined so they stay visible
    with the light shading."""
    return [Patch(facecolor=to_rgba(color, REGION_ALPHA), edgecolor=color,
                  label=label)
            for label, color in REGION_COLORS.items()]


daytime = (df['ghi'] > 0) & (solpos['zenith'] < 85)
by_region = aoi_region(df['aoi'])[daytime]

summary = pd.DataFrame({
    'hours': by_region.value_counts(sort=False),
    'NaN DNI': estimate['dni'][daytime].isna().groupby(
        by_region, observed=False).sum(),
})
for name in ['ghi', 'dni']:
    error = (estimate[name] - df[name])[daytime]
    grouped = error.groupby(by_region, observed=False)
    summary[name.upper() + ' MBD'] = grouped.mean()
    summary[name.upper() + ' RMSD'] = grouped.apply(
        lambda e: np.sqrt((e**2).mean()))
summary.index.name = 'region'

print('Errors in W/m². NaN values are excluded from MBD and RMSD.')
print(summary.round(1).to_string())

# %%
#
# This graph shows the estimated values vs. the original values, color-coded
# by AOI as in the other example.
#

sorted_df = df[daytime].sort_values('aoi')

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
for ax, name in zip(axes, ['ghi', 'dni']):
    original = sorted_df[name]
    estimated = estimate.loc[sorted_df.index, name]
    pc = ax.scatter(original, estimated, c=sorted_df['aoi'], s=10,
                    cmap='jet', vmin=60, vmax=120, alpha=0.5)
    # identical limits and equal aspect put the 1:1 line at 45 degrees
    upper = 1.02 * max(original.max(), estimated.max())
    ax.plot([0, upper], [0, upper], 'k--', lw=1)
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_aspect('equal')
    ax.grid(True, alpha=.5)
    ax.set_xlabel(f'{name.upper()} original [W/m²]')
    ax.set_ylabel(f'{name.upper()} from POA [W/m²]')
fig.colorbar(pc, ax=axes, label='AOI [°]')
plt.show()

# %%
#
# Plotting the errors against AOI shows the three regions. Red marks along
# the zero line show hours where ``gti_dirint`` returned NaN.
#

fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
for ax, name in zip(axes, ['ghi', 'dni']):
    error = (estimate[name] - df[name])[daytime]
    ax.scatter(df['aoi'][daytime], error, s=6, color='k', alpha=0.3)
    missing = error.isna()
    ax.plot(df['aoi'][daytime][missing], np.zeros(missing.sum()), 'r|',
            ms=12, label='NaN estimate')
    ax.axvspan(80, 90, color=REGION_COLORS['80° ≤ AOI < 90°'],
               alpha=REGION_ALPHA)
    ax.axvspan(90, df['aoi'][daytime].max() + 1,
               color=REGION_COLORS['AOI ≥ 90°'], alpha=REGION_ALPHA)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_ylabel(f'{name.upper()} error [W/m²]')
handles, _ = axes[0].get_legend_handles_labels()
axes[0].legend(handles=handles + region_patches(), loc='upper left')
axes[-1].set_xlabel('AOI [°]')
plt.show()

# %%
#
# A clear day at 5-minute resolution
# ----------------------------------
# With hourly data, only one or two hours a day fall in each of the 80°–90°
# and ≥ 90° regions at this orientation. Data at 5-minute resolution, the
# shortest interval Marion evaluated [1]_, show how the estimates change as
# AOI passes through the regions during a day. Clear-sky irradiance for the
# same location stands in for the original values here.
#

IRRADIANCE_COLORS = {'ghi': 'C0', 'dni': 'C2', 'dhi': 'C3'}


def plot_day(ax, original, estimated, angle, solar_zenith, step):
    """Plot original (dashed) and estimated (solid) irradiance for one day,
    shading the 80°-90° and ≥ 90° AOI regions while the sun is up."""
    for name, color in IRRADIANCE_COLORS.items():
        ax.plot(original.index, original[name], color=color, ls='--',
                label=f'{name.upper()} (original)')
        ax.plot(estimated.index, estimated[name], color=color,
                label=f'{name.upper()} (from POA)')
    sun_up = solar_zenith < 90
    regions = aoi_region(angle)
    half_step = pd.Timedelta(step) / 2
    for label, color in REGION_COLORS.items():
        in_region = (regions == label) & sun_up
        # shade each run of consecutive times as one span
        run_id = (in_region != in_region.shift()).cumsum()[in_region]
        for _, run in run_id.groupby(run_id):
            ax.axvspan(run.index[0] - half_step, run.index[-1] + half_step,
                       color=color, alpha=REGION_ALPHA)
    one_hour = pd.Timedelta(hours=1)
    ax.set_xlim(sun_up.index[sun_up][0] - one_hour,
                sun_up.index[sun_up][-1] + one_hour)
    tz = angle.index.tz
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=3, tz=tz))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M', tz=tz))
    ax.set_xlabel('Local standard time')
    ax.set_ylabel('Irradiance [W/m²]')


def day_legend(fig, ax):
    handles, _ = ax.get_legend_handles_labels()
    fig.legend(handles=handles + region_patches(), loc='outside right center')


times_5min = pd.date_range('1990-06-30', periods=288, freq='5min',
                           tz=loc.tz)
solpos_5min = loc.get_solarposition(times_5min)
clearsky = loc.get_clearsky(times_5min, solar_position=solpos_5min)
poa_5min, aoi_5min = transpose(clearsky, solpos_5min)
estimate_5min = run_gti_dirint(poa_5min, aoi_5min, solpos_5min)

fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
plot_day(ax, clearsky, estimate_5min, aoi_5min, solpos_5min['zenith'],
         '5min')
ax.set_title('Clear sky, 1990-06-30, 5-minute data')
day_legend(fig, ax)
plt.show()

# %%
#
# In the middle of the day, most of the difference between the estimated
# and clear-sky DNI comes from DIRINT itself:
# :py:func:`~pvlib.irradiance.dirint` applied to the clear-sky GHI gives
# similar DNI. In the 80°–90° region late in the day, DNI first drops close
# to zero while GHI is underestimated, and then becomes NaN while GHI is
# overestimated. At AOI ≥ 90°, the alternate method takes over.
#

# %%
#
# A partly cloudy day
# -------------------
# Back to the hourly TMY data: the same AOI regions on a partly cloudy day.
# The 18:30 hour has AOI ≥ 90°, so its estimates come from the alternate
# method.
#

day = '1990-06-15'

fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
plot_day(ax, df.loc[day], estimate.loc[day], df.loc[day, 'aoi'],
         solpos.loc[day, 'zenith'], '1h')
ax.set_title(f'Partly cloudy day, {day}, hourly TMY data')
day_legend(fig, ax)
plt.show()

# %%
#
# Notes
# -----
# * Estimates for AOI between about 80° and 90° are poor, as the
#   :py:func:`~pvlib.irradiance.gti_dirint` documentation warns.
# * At some times with AOI above 80°, ``gti_dirint`` returns NaN, because
#   the zenith-independent clearness index it passes to DIRINT is greater
#   than 1, outside the range covered by the DIRINT model.
# * Estimates for AOI ≥ 90° need times earlier or later in the same morning
#   or afternoon with AOI between 65° and 80°. Mornings and afternoons are
#   grouped by the calendar date of ``times``, so use timestamps in local
#   time.
# * Real POA measurements will show larger errors than seen here, because
#   errors from the forward and reverse transposition models will both be
#   present.
