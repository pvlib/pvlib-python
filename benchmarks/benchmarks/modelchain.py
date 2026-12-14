"""
ASV benchmarks for modelchain.py
"""

import pandas as pd
from pvlib import location, modelchain, pvsystem, temperature


class PVWattsModelChain:
    params = [1, 30, 365]  # number of days at hourly resolution
    param_names = ['ndays']

    def setup(self, ndays):
        self.times = pd.date_range(start='20180601', freq='1h',
                                   periods=24 * ndays,
                                   tz='Etc/GMT+7')
        self.location = location.Location(35.1, -106.6, tz='Etc/GMT+7')
        sapm_parameters = temperature.TEMPERATURE_MODEL_PARAMETERS['sapm']
        tparams = sapm_parameters['open_rack_glass_glass']
        system = pvsystem.PVSystem(
            surface_tilt=30,
            surface_azimuth=180,
            module_parameters={'pdc0': 4500, 'gamma_pdc': -0.003},
            inverter_parameters={'pdc0': 4000, 'eta_inv_nom': 0.96},
            temperature_model_parameters=tparams,
        )
        self.modelchain = modelchain.ModelChain.with_pvwatts(
            system, self.location)
        self.weather = self.location.get_clearsky(self.times)
        self.weather['temp_air'] = 20
        self.weather['wind_speed'] = 2

    def time_run_model(self, ndays):
        self.modelchain.run_model(self.weather)
