"""The mock Capabilities devices, driven without a thread or Qt, as a script would with apply_write()"""
import importlib.util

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

from pymodaq_plugins_mock.devices import stage as stage_module
from pymodaq_plugins_mock.devices.stage import MockStage


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(stage_module.time, 'monotonic', clock)
    return clock


@pytest.fixture
def stage(clock):
    stage = MockStage()
    settings = make_plugin_settings(MockStage)
    stage.open(settings)
    stage.settings = settings
    return stage


def write(stage, name, value):
    return apply_write(stage, Capabilities.from_device(MockStage), name, value, stage.settings)


def position(stage, axis):
    return float(stage.read([f'{axis}_readback'])[f'{axis}_readback'][0])


def motion(stage):
    return str(stage.read(['motion'])['motion'][0])


def test_declarations():
    check_device_class(MockStage)
    caps = Capabilities.from_device(MockStage)
    assert {c.name for c in caps.controls} == {'x', 'y', 'z', 'x_enable', 'y_enable', 'z_enable'}
    assert {m.name for m in caps.measurements} == {'x_readback', 'y_readback', 'z_readback', 'motion'}
    assert caps.control('x').readback == 'x_readback'


def test_the_port_is_a_connection_setting_and_unplugged_does_not_open(clock):
    from pymodaq.control_modules.devices.connection import connection_paths
    assert connection_paths(MockStage.params) == [('port',)]
    settings = make_plugin_settings(MockStage)
    settings.child('port').setValue('unplugged')
    with pytest.raises(ConnectionError):
        MockStage().open(settings)


def test_a_disabled_axis_refuses_to_move(stage):
    with pytest.raises(RuntimeError, match='x is disabled'):
        write(stage, 'x', 5)


def test_an_axis_moves_at_the_set_speed(stage, clock):
    write(stage, 'x_enable', 'enabled')
    write(stage, 'x', 5)
    assert motion(stage) == 'moving'
    clock.now += 0.2  # 10 mm/s
    assert position(stage, 'x') == pytest.approx(2)
    clock.now += 1
    assert position(stage, 'x') == pytest.approx(5)
    assert motion(stage) == 'idle'
    assert position(stage, 'y') == 0


def test_speed_setting(stage, clock):
    write(stage, 'y_enable', 'enabled')
    stage.settings.child('speed').setValue(1)
    stage.commit_settings(stage.settings.child('speed'))
    write(stage, 'y', 5)
    clock.now += 2
    assert position(stage, 'y') == pytest.approx(2)


def test_stop_freezes_the_target_where_the_axis_is(stage, clock):
    write(stage, 'z_enable', 'enabled')
    write(stage, 'z', 8)
    clock.now += 0.3
    stop = Capabilities.from_device(MockStage).control('z').actions['stop']
    assert stop.callback(stage) == pytest.approx(3)  # the new target, shown by the GUI
    clock.now += 1
    assert position(stage, 'z') == pytest.approx(3)
    assert motion(stage) == 'idle'


def simulate(stage, fault):
    stage.settings.child('simulate').setValue(fault)
    stage.commit_settings(stage.settings.child('simulate'))


def test_a_simulated_read_error_ends_with_the_fault(stage):
    simulate(stage, 'read error')
    with pytest.raises(ConnectionError):
        stage.read(['x_readback'])
    simulate(stage, 'none')
    assert position(stage, 'x') == 0


def test_a_simulated_slow_read_answers_late(stage, monkeypatch):
    waits = []
    monkeypatch.setattr(stage_module.time, 'sleep', waits.append)
    position(stage, 'x')
    assert waits == []
    simulate(stage, 'slow read')
    position(stage, 'x')
    assert waits == [stage_module.SLOW_READ_S]


def test_a_simulated_stuck_axis_stays_until_the_fault_ends(stage, clock):
    write(stage, 'x_enable', 'enabled')
    write(stage, 'x', 5)
    clock.now += 0.2
    simulate(stage, 'stuck axis')
    clock.now += 10
    assert position(stage, 'x') == pytest.approx(2)  # where it was when it got stuck
    assert motion(stage) == 'moving'
    simulate(stage, 'none')
    clock.now += 0.1
    assert position(stage, 'x') == pytest.approx(3)  # goes on from there, without a jump


def test_a_fault_chosen_before_opening_is_there_once_open(clock):
    settings = make_plugin_settings(MockStage)
    settings.child('simulate').setValue('read error')
    stage = MockStage()
    stage.open(settings)
    with pytest.raises(ConnectionError):
        stage.read(['motion'])


def test_through_the_device_thread(qtbot):
    """As the Dashboard drives it: one hardware thread, a Controller, a settling move"""
    from pymodaq.control_modules.devices.device_registry import DeviceKey, DeviceRegistry

    registry = DeviceRegistry()
    try:
        controller = registry.attach(DeviceKey(hardware_class=MockStage, controller_id=0), MockStage)
        controller.thread.ini_hardware()
        assert controller.connected
        with qtbot.waitSignal(controller.written, timeout=2000):
            controller.x_enable = 'enabled'
        with qtbot.waitSignal(controller.written, timeout=2000):
            controller.x = 1.0
        latest = {}

        def read_until(name, expected):
            def check():
                controller.read(name, lambda data: latest.__setitem__(name, data[0]))
                assert latest.get(name) == expected
            qtbot.waitUntil(check, timeout=3000)

        read_until('x_readback', pytest.approx(1.0))  # 0.1 s at 10 mm/s
        read_until('motion', 'idle')
    finally:
        registry.close_all()
