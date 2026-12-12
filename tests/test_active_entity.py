"""A load's active entity: leave the load alone while it is somewhere else.

The case this exists for is a car whose charger switch and charging amps are
the car's own, so they work wherever it is plugged in. Without an active
entity, plugging in away from home tripped the can turn on veto and the car
was told to stop charging within a cycle.
"""

from datetime import datetime, timedelta

from conftest import FakeHass, build, load

from custom_components.zerogrid.const import ENABLE_LOAD_CONTROL_SWITCH_ID

CAR = "Car Charger"
HOT_WATER = "Hot Water Cylinder"


def _house(hass: FakeHass | None = None):
    """A house set up like the one that hit this: a car whose constraint is
    only met at home, assumed always under control, with an active entity."""
    return build(
        {
            "max_total_load_amps": 63.0,
            "max_grid_import_amps": 63.0,
            "max_solar_generation_amps": 0.0,
            "house_consumption_amps_entity": "sensor.house_current",
            "controllable_loads": [
                load(
                    HOT_WATER,
                    "switch.hot_water",
                    "sensor.hot_water_current",
                    min_amps=14.0,
                    max_amps=14.0,
                ),
                load(
                    CAR,
                    "switch.car_charger",
                    "sensor.car_charger_current",
                    min_amps=1.0,
                    max_amps=32.0,
                    throttle_amps_entity="number.car_charging_amps",
                    min_toggle_interval_seconds=1800,
                    can_turn_on_entity="binary_sensor.car_can_charge",
                    assume_always_under_load_control=True,
                    active_entity="binary_sensor.car_at_home",
                ),
            ],
        },
        hass=hass,
    )


def _go_away_and_charge(house, setpoint: float = 16.0) -> None:
    """Drive off, then plug in at a public charger that starts the car."""
    house.set_active(CAR, "off")
    house.set_can_turn_on(CAR, False)  # not plugged into the home charger
    house.set_throttle_setpoint(CAR, setpoint)
    house.set_switch(CAR, True)  # the car starts charging by itself


def test_a_car_charging_away_from_home_is_not_turned_off():
    house = _house()
    house.set_house_amps(5.0)
    _go_away_and_charge(house)
    house.clear_calls()

    for _ in range(3):
        house.recalculate()

    assert not house.was_turned_off(CAR)
    assert house.setpoint_for(CAR) is None  # never throttled either
    assert not house.state.controllable_loads[CAR].is_under_load_control


def test_without_an_active_entity_the_away_car_is_still_turned_off():
    """The behaviour the active entity exists to avoid, kept as a baseline."""
    house = _house()
    house.config.controllable_loads[CAR].active_entity = None
    house.set_house_amps(5.0)
    house.set_can_turn_on(CAR, False)
    house.set_switch(CAR, True)
    house.clear_calls()

    house.recalculate()

    assert house.was_turned_off(CAR)


def test_an_inactive_load_is_not_turned_on_however_much_power_there_is():
    house = _house()
    house.set_active(CAR, "off")
    house.set_can_turn_on(CAR, True)
    house.set_house_amps(0.0)
    house.clear_calls()

    house.recalculate()

    assert not house.was_turned_on(CAR)


def test_an_inactive_load_is_not_counted_against_the_house():
    """Its meter is not on this supply, so it must not be subtracted from the
    house reading - that would advertise headroom that does not exist."""
    house = _house()
    _go_away_and_charge(house)
    house.set_load_amps(CAR, 16.0)
    house.set_house_amps(5.0)

    house.available_power()

    assert house.uncontrolled_amps() == 5.0
    assert house.available_amps() == 58.0


def test_an_inactive_load_takes_no_share_of_the_power():
    house = _house()
    _go_away_and_charge(house)
    house.set_house_amps(5.0)

    house.recalculate()

    assert house.plan.controllable_loads[CAR].expected_load_amps == 0.0
    assert house.was_turned_on(HOT_WATER)


def test_coming_home_still_charging_hands_the_car_back_to_load_control():
    house = _house()
    house.set_house_amps(5.0)
    _go_away_and_charge(house, setpoint=32.0)
    house.recalculate()

    house.set_active(CAR, "on")
    house.set_can_turn_on(CAR, True)
    house.set_house_amps(45.0)  # 32A car on top of the house
    house.set_load_amps(CAR, 32.0)
    house.state.controllable_loads[CAR].last_toggled = (
        datetime.now() - timedelta(hours=1)
    )
    house.clear_calls()

    house.recalculate()

    car = house.state.controllable_loads[CAR]
    assert car.is_under_load_control
    assert not house.was_turned_off(CAR)
    assert house.plan.controllable_loads[CAR].is_on


def test_coming_home_charging_is_throttled_to_what_is_left():
    house = _house()
    house.set_house_amps(5.0)
    _go_away_and_charge(house, setpoint=32.0)
    house.recalculate()

    house.set_active(CAR, "on")
    house.set_can_turn_on(CAR, True)
    house.set_load_amps(CAR, 32.0)
    house.set_house_amps(32.0 + 25.0)  # 25A of other house load
    house.clear_calls()

    house.recalculate()

    # Its meter is not trusted until the measurement delay has passed, so it is
    # budgeted cautiously at first - dialled back, never pushed up.
    assert house.setpoint_for(CAR) < 32.0
    house.set_throttle_setpoint(CAR, house.setpoint_for(CAR))

    # Once the delay is over its own meter is used: 63A - 25A of other load
    # leaves 38A, the hot water cylinder (higher priority) takes 14A first.
    car = house.state.controllable_loads[CAR]
    car.on_since = datetime.now() - timedelta(minutes=5)
    car.last_throttled = datetime.now() - timedelta(minutes=5)
    house.adopt(HOT_WATER, amps=14.0)
    house.set_load_amps(CAR, house.setpoint_for(CAR))
    house.set_house_amps(house.setpoint_for(CAR) + 14.0 + 25.0)
    house.recalculate()

    assert house.setpoint_for(CAR) == 24.0


def test_coming_home_unplugged_does_not_veto_or_turn_anything_on():
    house = _house()
    house.set_house_amps(5.0)
    house.set_active(CAR, "off")
    house.set_can_turn_on(CAR, False)
    house.recalculate()

    house.set_active(CAR, "on")
    house.clear_calls()
    house.recalculate()

    assert not house.was_turned_on(CAR)
    assert not house.was_turned_off(CAR)


def test_coming_home_on_without_assume_always_is_treated_as_manually_on():
    house = _house()
    house.config.controllable_loads[CAR].assume_always_under_load_control = False
    house.set_house_amps(5.0)
    _go_away_and_charge(house)
    house.recalculate()

    house.set_active(CAR, "on")
    house.clear_calls()
    house.recalculate()

    assert not house.state.controllable_loads[CAR].is_under_load_control
    assert not house.was_turned_off(CAR)


def test_an_unavailable_active_entity_keeps_the_load_managed():
    """Losing the signal must not stop us budgeting a load that may be here."""
    house = _house()
    house.set_active(CAR, "unavailable")
    house.set_house_amps(5.0)
    house.set_can_turn_on(CAR, False)
    house.set_switch(CAR, True)
    house.clear_calls()

    house.recalculate()

    assert house.state.controllable_loads[CAR].is_active
    assert house.was_turned_off(CAR)


def test_a_load_inactive_at_start_up_is_not_taken_under_control():
    hass = FakeHass()
    hass.states.set("binary_sensor.car_at_home", "off")
    hass.states.set("switch.car_charger", "on")
    house = _house(hass)
    hass.states.set("switch.car_charger", "on")  # build seeds switches off

    car = house.state.controllable_loads[CAR]
    assert not car.is_active
    assert not car.is_under_load_control

    house.set_house_amps(5.0)
    house.set_can_turn_on(CAR, False)
    house.clear_calls()
    house.recalculate()
    assert not house.was_turned_off(CAR)


def test_safety_abort_leaves_an_inactive_load_alone():
    house = _house()
    house.set_house_amps(5.0)
    _go_away_and_charge(house)
    house.adopt(HOT_WATER, amps=14.0)
    house.clear_calls()

    house.abort(force=True)

    assert house.was_turned_off(HOT_WATER)
    assert not house.was_turned_off(CAR)


def test_re_enabling_load_control_does_not_claim_an_inactive_load():
    house = _house()
    house.set_house_amps(5.0)
    _go_away_and_charge(house)
    house.entities[ENABLE_LOAD_CONTROL_SWITCH_ID].is_on = False
    house.recalculate()
    house.entities[ENABLE_LOAD_CONTROL_SWITCH_ID].is_on = True
    house.clear_calls()

    house.recalculate()

    assert not house.state.controllable_loads[CAR].is_under_load_control
    assert not house.was_turned_off(CAR)


def test_going_inactive_clears_a_command_backoff():
    house = _house()
    car = house.state.controllable_loads[CAR]
    car.command_failures = 2
    car.command_retry_after = datetime.now() + timedelta(minutes=5)
    house.entities["unresponsive_sensors"][CAR].update_state(True)

    house.set_active(CAR, "off")

    assert car.command_failures == 0
    assert car.command_retry_after is None
    assert house.entities["unresponsive_sensors"][CAR].state is False
