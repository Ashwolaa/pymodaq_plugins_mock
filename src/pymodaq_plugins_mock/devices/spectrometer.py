"""A mock spectrometer, as a Capabilities device (after PyMoDAQ's hardware_module_example.py).

A 1D spectrum read with the others in one ``read()``, a temperature and a status answered by their own methods
(``get='_read_...'``), an exposure and a trigger source read back from what was last written (``get=STORED``),
and an ``averaging`` setting that is not a quantity. Needs PyMoDAQ with ``pymodaq.control_modules.hardware``.
"""
import time

import numpy as np

from pymodaq.control_modules.hardware.capabilities import STORED, control, measurement

N_PIXELS = 256
LONG_EXPOSURE_MS = 500  # above it, the spectrometer turns averaging off by itself


class _Readings(dict):
    """What ``read()`` returns: one array per requested quantity, looked up like a DataToExport."""

    def get_data_from_name(self, name):
        return self[name]


class MockSpectrometer:
    """A spectrum of ``N_PIXELS`` points whose signal scales with the exposure and whose noise shrinks with the
    averaging.

    The spectrum, the temperature and the status drift with the time the device has been open, not with the
    number of reads, so they move at the same pace whether or not one of them is grabbed. Above
    ``LONG_EXPOSURE_MS`` the device sets ``averaging`` to 1 itself, and its settings follow.
    """

    params = [
        {'title': 'Averaging:', 'name': 'averaging', 'type': 'int', 'value': 8, 'limits': (1, 1000),
         'tip': f'Reads averaged into the spectrum; turned off above {LONG_EXPOSURE_MS} ms exposure'},
    ]

    spectrum = measurement(units='counts', shape=(N_PIXELS,), label='Spectrum')
    temperature = measurement(units='K', label='Sensor temperature', get='_read_temperature')
    status = measurement(values=['idle', 'running'], label='Device state', get='_read_status')
    exposure = control(units='ms', lo=1, hi=1000, label='Exposure', get=STORED, post_set='_clamp_averaging')
    trigger = control(values=['internal', 'external'], label='Trigger source', get=STORED)

    def __init__(self):
        self.exposure = 10.0
        self.trigger = 'internal'
        self._averaging = 8
        self._start = time.monotonic()
        self._settings = None

    def _elapsed(self) -> float:
        return time.monotonic() - self._start

    def open(self, settings):
        self._settings = settings
        self._averaging = settings['averaging']
        self._start = time.monotonic()

    def close(self):
        pass

    def read(self, names=None, fresh=True):
        readings = _Readings()
        for name in names or ['spectrum']:
            if name == 'spectrum':
                x = np.linspace(0, 4 * np.pi, N_PIXELS)
                signal = (np.sin(x + self._elapsed()) + 1.5) * self.exposure / 10
                noise = np.random.normal(0, 0.15 / np.sqrt(max(self._averaging, 1)), size=N_PIXELS)
                readings[name] = signal + noise
        return readings

    def _read_temperature(self):
        return np.array([293.1 + 0.5 * np.sin(self._elapsed())])

    def _read_status(self):
        return np.array(['running' if np.sin(self._elapsed()) > 0 else 'idle'])

    def _clamp_averaging(self, value):
        if value > LONG_EXPOSURE_MS and self._averaging != 1:
            self._averaging = 1
            if self._settings is not None:
                self._settings.child('averaging').setValue(1)  # the device's own change: the settings follow

    def commit_settings(self, param):
        if param.name() == 'averaging':
            self._averaging = param.value()
