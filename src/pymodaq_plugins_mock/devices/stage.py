"""A mock three-axis stage, as a Capabilities device.

Each axis is a target (a control, settling on its readback) plus an enable switch. The positions move
towards their targets at the ``speed`` setting, and only advance when the device is read, so there is
no background thread to stop. Needs PyMoDAQ with ``pymodaq.devices``.
"""
import time

import numpy as np

from pymodaq.devices import Capabilities, Device, control, measurement

AXES = ('x', 'y', 'z')
SLOW_READ_S = 2.0  # how long a read takes with the 'slow read' fault


def _axis(axis: str, hi: float):
    """The enable switch and the target of one axis."""

    def set_target(stage, value):
        if not stage._enabled[axis]:
            raise RuntimeError(f'{axis} is disabled')
        stage._target[axis] = float(value)

    def stop(stage):
        """Freeze the target where the axis is now, as a motor's stop does."""
        stage._advance()
        stage._target[axis] = stage._position[axis]
        return stage._target[axis]

    def set_enabled(stage, value):
        stage._enabled[axis] = value == 'enabled'

    enable = control(values=['disabled', 'enabled'], merge_into=axis, set=set_enabled)
    target = control(units='mm', lo=0, hi=hi, epsilon=0.01, label=axis.upper(), ui_add=('slider',),
                     readback=True, set=set_target, stop=stop)
    return enable, target


class MockStage(Device):
    """Three axes x, y, z (in mm), each with a readback ``<axis>_readback``, and a ``motion`` status.

    Its ``port`` is a connection setting (kept in the experiment, not in the states): the stage does not open
    on ``'unplugged'``.

    The axes start disabled: a move of a disabled axis fails until its Enable is set.

    Its ``simulate`` setting plays a fault, to see how a program copes with one: reads taking ``SLOW_READ_S``,
    reads failing as with the cable pulled, or axes no longer moving, whose target is then never reached.
    """

    params = [
        {'title': 'Port:', 'name': 'port', 'type': 'list', 'value': 'COM1',
         'limits': ['COM1', 'COM2', 'COM3', 'unplugged'], 'connection': True,
         'tip': 'Where the stage is plugged (a fake port): a connection setting, kept in the experiment. '
                'The stage does not open on "unplugged"'},
        {'title': 'Speed:', 'name': 'speed', 'type': 'float', 'value': 10.0, 'limits': (0.1, 100),
         'suffix': 'mm/s', 'tip': 'Speed of every axis'},
        {'title': 'Simulate:', 'name': 'simulate', 'type': 'list', 'value': 'none',
         'limits': ['none', 'slow read', 'read error', 'stuck axis'],
         'tip': f'A fault to play. "slow read": every read takes {SLOW_READ_S:g} s. "read error": every read fails. '
                '"stuck axis": the axes stop where they are, so a move never settles'},
    ]

    x_enable, x = _axis('x', 50)
    y_enable, y = _axis('y', 50)
    z_enable, z = _axis('z', 10)
    motion = measurement(values=['idle', 'moving'])

    def __init__(self):
        self._target = {axis: 0.0 for axis in AXES}
        self._position = {axis: 0.0 for axis in AXES}
        self._enabled = {axis: False for axis in AXES}
        self._speed = 10.0
        self._fault = 'none'
        self._last_update = time.monotonic()
        self._axis_of_readback = {c.readback: c.name for c in Capabilities.from_device(type(self)).controls
                                  if c.readback}

    def open(self, settings):
        if settings.child('port').value() == 'unplugged':
            raise ConnectionError('No stage on this port: choose COM1, COM2 or COM3')
        self._speed = settings.child('speed').value()
        self._fault = settings.child('simulate').value()
        self._last_update = time.monotonic()

    def close(self):
        pass

    def commit_settings(self, param):
        if param.name() == 'speed':
            self._advance()  # the time elapsed so far ran at the old speed
            self._speed = param.value()
        elif param.name() == 'simulate':
            self._advance()  # up to now under the previous fault
            self._fault = param.value()

    def _advance(self) -> None:
        """Move every axis towards its target for the time elapsed since the last update."""
        now = time.monotonic()
        step = self._speed * (now - self._last_update)
        self._last_update = now
        if self._fault == 'stuck axis':
            return
        for axis in AXES:
            error = self._target[axis] - self._position[axis]
            self._position[axis] += float(np.clip(error, -step, step))

    def read(self, names):
        if self._fault == 'slow read':
            time.sleep(SLOW_READ_S)
        elif self._fault == 'read error':
            raise ConnectionError('The stage does not answer (simulated)')
        self._advance()
        readings = {}
        for name in names:
            if name in self._axis_of_readback:
                readings[name] = np.array([self._position[self._axis_of_readback[name]]])
            elif name == 'motion':
                moving = any(abs(self._target[a] - self._position[a]) > 1e-9 for a in AXES)
                readings[name] = np.array(['moving' if moving else 'idle'])
        return readings
