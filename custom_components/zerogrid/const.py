"""Constants for the ZeroGrid integration."""

from homeassistant.config_entries import ConfigEntry
from homeassistant.helpers.device_registry import DeviceInfo

DOMAIN = "zerogrid"
ENABLE_LOAD_CONTROL_SWITCH_ID = f"{DOMAIN}_enable_load_control"
ALLOW_GRID_IMPORT_SWITCH_ID = f"{DOMAIN}_allow_grid_import"

# Entity domains that can be used as a controllable load's switch entity.
# All of these expose turn_on/turn_off services, which is all we need to shed
# or restore a load.
LOAD_SWITCH_DOMAINS = ["switch", "input_boolean", "climate", "humidifier"]

# What load control is doing with a load, as reported by its status sensor.
LOAD_STATUS_CONTROLLED = "controlled"  # On, and ZeroGrid is running it
LOAD_STATUS_WAITING = "waiting"  # Off until there is power for it
LOAD_STATUS_BLOCKED = "blocked"  # Off because its can turn on entity forbids it
LOAD_STATUS_MANUAL = "manual"  # On, but not switched on by ZeroGrid
LOAD_STATUS_UNRESPONSIVE = "unresponsive"  # Not accepting commands
LOAD_STATUS_INACTIVE = "inactive"  # Its active entity is off
LOAD_STATUS_DISABLED = "disabled"  # Load control is switched off
LOAD_STATUSES = [
    LOAD_STATUS_CONTROLLED,
    LOAD_STATUS_WAITING,
    LOAD_STATUS_BLOCKED,
    LOAD_STATUS_MANUAL,
    LOAD_STATUS_UNRESPONSIVE,
    LOAD_STATUS_INACTIVE,
    LOAD_STATUS_DISABLED,
]


def get_device_info(entry: ConfigEntry) -> DeviceInfo:
    """Get device info for the ZeroGrid load controller."""
    return DeviceInfo(
        identifiers={(DOMAIN, entry.entry_id)},
        name="ZeroGrid Load Controller",
        manufacturer="ZeroGrid",
        model="Load Controller",
        entry_type=None,
    )
