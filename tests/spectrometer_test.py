"""The mock spectrometer, driven without a thread or Qt, as a script would with apply_write()"""
import importlib.util

import numpy as np
import pytest

try:
    available = importlib.util.find_spec('pymodaq.devices') is not None
except ModuleNotFoundError:  # pymodaq is not installed
    available = False
if not available:
    pytest.skip('The Capabilities devices need a PyMoDAQ with pymodaq.devices',
                allow_module_level=True)

from pymodaq.control_modules.devices.capabilities import Capabilities, apply_write
from pymodaq.control_modules.devices.declaration_check import check_device_class
from pymodaq.control_modules.devices.device_thread import make_plugin_settings

from pymodaq_plugins_mock.devices.spectrometer import LONG_EXPOSURE_MS, N_PIXELS, MockSpectrometer


@pytest.fixture
def spectrometer():
    spectrometer = MockSpectrometer()
    spectrometer.settings = make_plugin_settings(MockSpectrometer)
    spectrometer.open(spectrometer.settings)
    return spectrometer


def write(spectrometer, name, value):
    return apply_write(spectrometer, Capabilities.from_device(MockSpectrometer), name, value,
                       spectrometer.settings)


def spectrum(spectrometer):
    return spectrometer.read(['spectrum'])['spectrum']


def test_declarations():
    check_device_class(MockSpectrometer)
    caps = Capabilities.from_device(MockSpectrometer)
    assert {q.name for q in caps.measurements} == {'spectrum', 'temperature', 'status'}
    assert {q.name for q in caps.controls} == {'exposure', 'trigger'}
    assert caps.measurements[0].shape == (N_PIXELS,)


def test_the_signal_scales_with_the_exposure(spectrometer):
    low = spectrum(spectrometer).mean()
    write(spectrometer, 'exposure', 100.0)
    assert spectrometer.exposure == 100.0  # get=STORED reads back the last write
    assert spectrum(spectrometer).mean() == pytest.approx(10 * low, rel=0.1)


def test_averaging_shrinks_the_noise(spectrometer):
    def noise(averaging):
        spectrometer._averaging = averaging
        spectrometer._elapsed = lambda: 0.0  # the same shape for both
        return np.std(spectrum(spectrometer) - spectrum(spectrometer))
    assert noise(1000) < noise(1) / 10


def test_a_long_exposure_turns_averaging_off(spectrometer):
    write(spectrometer, 'exposure', LONG_EXPOSURE_MS + 1)
    assert spectrometer._averaging == 1 and spectrometer.settings['averaging'] == 1


def test_the_averaging_setting(spectrometer):
    spectrometer.settings.child('averaging').setValue(50)
    spectrometer.commit_settings(spectrometer.settings.child('averaging'))
    assert spectrometer._averaging == 50


def test_temperature_and_status(spectrometer):
    assert 292 < float(spectrometer._read_temperature()[0]) < 294
    assert str(spectrometer._read_status()[0]) in ('idle', 'running')
    write(spectrometer, 'trigger', 'external')
    assert spectrometer.trigger == 'external'
