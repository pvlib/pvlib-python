"""
Reverse transposition with GTI-DIRINT
=====================================

Estimate GHI, DNI and DHI from plane-of-array irradiance.
"""

# %%
#
# Introduction
# ------------
# When irradiance is measured on a tilted plane, it can be useful to
# estimate the GHI, DNI and DHI that produced it. This is called reverse
# transposition. The GTI-DIRINT model [1]_ does this by modifying the DIRINT
# model [2]_ to start from plane-of-array (POA) irradiance instead of GHI.
# It is available in pvlib as :py:func:`pvlib.irradiance.gti_dirint`.
#
# The model has two parts, depending on the angle of incidence (AOI):
#
# * If AOI is less than 90°, the model estimates DNI and DHI, transposes them
#   back to the tilted plane, and compares the result to the measured POA
#   irradiance. It adjusts the input and tries again until the two are within
#   1 W/m² or it reaches 30 iterations.
# * If AOI is 90° or more, the POA irradiance has no direct component to work
#   with. Instead, the model assumes that sky conditions are similar to those
#   earlier or later in the same morning or afternoon, when AOI was between
#   65° and 80°.
#
#
# This example uses the same weather data and array orientation as
# :ref:`sphx_glr_gallery_irradiance-transposition_plot_rtranpose_year.py`,
# which demonstrates the Driesse reverse transposition method.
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
# Read a TMY3 file, shift the timestamps to the middle of the hour, and
# calculate solar position.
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
# First we calculate POA irradiance for an array tilted 30 degrees and facing
# 30 degrees east of south.
#
# We only want to see errors from the reverse transposition, so we use the
# same Perez model inputs that ``gti_dirint`` uses internally: a solar
# constant of 1370 W/m² and airmass from the Kasten (1966) model. Note that
# ``gti_dirint`` expects the true zenith, not the apparent zenith.
#

TILT = 30
ORIENT = 150
ALBEDO = 0.25


def transpose(irradiance, solpos):
    """Calculate POA irradiance and AOI."""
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
# Now estimate GHI, DNI and DHI from the POA irradiance. ``gti_dirint`` is
# fast enough to run on the whole year. It needs a continuous time series
# because each estimate also depends on the data around it.
#
# The function warns if some of the points do not converge. Some of these are
# at night, so here we only print the number of points.
#


def run_gti_dirint(poa_global, angle, solpos):
    """Run gti_dirint and print the number of points that didn't converge."""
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
# Next, compare the estimates to the original values for three ranges of AOI:
# less than 80°, 80° to 90°, and 90° or more. We only use times with solar
# zenith less than 85° because hourly data do not work well around sunrise and
# sunset.
#

REGION_LABELS = ['AOI < 80°', '80° ≤ AOI < 90°', 'AOI ≥ 90°']
REGION_COLORS = {'80° ≤ AOI < 90°': 'C1', 'AOI ≥ 90°': 'C4'}
REGION_ALPHA = 0.07


def aoi_region(angle):
    return pd.cut(angle, [0, 80, 90, 180], right=False, labels=REGION_LABELS)


def region_patches():
    """Legend entries for the shaded AOI ranges."""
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
# Plot the estimated values against the original values, colored by AOI.
#

sorted_df = df[daytime].sort_values('aoi')

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
for ax, name in zip(axes, ['ghi', 'dni']):
    original = sorted_df[name]
    estimated = estimate.loc[sorted_df.index, name]
    pc = ax.scatter(original, estimated, c=sorted_df['aoi'], s=10,
                    cmap='jet', vmin=60, vmax=120, alpha=0.5)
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
# The pattern is easier to see if we plot the errors against AOI. Any hours
# where ``gti_dirint`` returned NaN are marked in red.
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
# With hourly data, only a few points per day have AOI greater than 80°. For a
# closer look, we can repeat the calculation for a single clear day at 5-minute
# resolution. Here the original values are from a clear-sky model.
#

IRRADIANCE_COLORS = {'ghi': 'C0', 'dni': 'C2', 'dhi': 'C3'}


def plot_day(ax, original, estimated, angle, solar_zenith, step):
    """Plot original and estimated irradiance for one day."""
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
        # shade consecutive times together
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
# The estimated DNI is too low in the middle of the day. Most of this comes
# from the DIRINT model itself, and :py:func:`~pvlib.irradiance.dirint` gives
# similar results when used with the clear-sky GHI. The estimates are much
# worse late in the day, when AOI is between 80° and 90°.
#

# %%
#
# A partly cloudy day
# -------------------
# Now look at a partly cloudy day in the hourly TMY data. AOI is greater than
# 90° after 18:00, so those estimates depend on conditions earlier in the
# afternoon.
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
# * Expect larger errors with real measurements. In this example the same
#   transposition model was used in both directions.
# * Use local time for ``times``. When AOI is 90° or more, ``gti_dirint``
#   looks for other data from the same calendar date.
