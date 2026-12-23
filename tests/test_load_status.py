"""The status sensor that says what load control is doing with each load."""

from datetime import datetime

import pytest

import custom_components.zerogrid as zerogrid
from custom_components.zerogrid.config import ControllableLoadConfig
from custom_components.zerogrid.const import LOAD_STATUSES
from custom_components.zerogrid.state import ControllableLoadState

CYLINDER = "Hot Water Cylinder"


class StatusSensor:
    """Records the last status it was given."""

    state = None

    def update_state(self, status):
        self.state = status


@pytest.fixture
def sensors(house):
    found = {name: StatusSensor() for name in house.config.controllable_loads}
    house.hass.data[zerogrid.DOMAIN][house.entry_id]["entities"][
        "load_status_sensors"
    ] = found
    return found


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"is_on": True, "is_under_load_control": True}, "controlled"),
        ({"is_on": True}, "manual"),
        ({}, "waiting"),
        ({"can_turn_on": False}, "blocked"),
        ({"is_on": True, "is_under_load_control": True, "can_turn_on": False}, "controlled"),
        ({"is_on": True, "is_under_load_control": True, "command_failures": 1}, "unresponsive"),
        ({"is_on": True, "is_active": False}, "inactive"),
    ],
)
def test_status(changes, expected):
    config = ControllableLoadConfig()
    config.can_turn_on_entity = "binary_sensor.allowed"
    load = ControllableLoadState()
    for key, value in changes.items():
        setattr(load, key, value)

    assert expected in LOAD_STATUSES
    assert zerogrid.get_load_status(config, load, True) == expected
    assert zerogrid.get_load_status(config, load, False) == "disabled"


def test_a_constraint_only_blocks_a_load_that_has_one():
    load = ControllableLoadState()
    load.can_turn_on = False
    assert zerogrid.get_load_status(ControllableLoadConfig(), load, True) == "waiting"


def test_recalculating_reports_a_load_it_turned_on(house, sensors):
    house.set_house_amps(1.0)
    house.recalculate()
    assert house.was_turned_on(CYLINDER)
    assert sensors[CYLINDER].state == "controlled"


def test_a_failed_command_is_reported_until_one_gets_through(house, sensors):
    entity = house.config.controllable_loads[CYLINDER].switch_entity
    house.hass.services.fail_entities[entity] = TimeoutError()
    house.set_house_amps(1.0)
    house.recalculate()
    assert sensors[CYLINDER].state == "unresponsive"

    house.hass.services.fail_entities.clear()
    house.state.controllable_loads[CYLINDER].command_retry_after = datetime.now()
    house.recalculate()
    assert sensors[CYLINDER].state == "controlled"


def test_a_safety_abort_is_reported(house, sensors):
    house.adopt(CYLINDER, amps=14.0)
    house.set_house_amps(15.0)
    house.recalculate()
    assert sensors[CYLINDER].state == "controlled"
    house.abort(force=True)
    assert sensors[CYLINDER].state == "waiting"
