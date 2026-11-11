"""Profile preferences (JSON) under LOCALAPPDATA\\BasePilot, next to player_list.json."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List, Optional

from app.utils.common import ensure_dir, get_user_app_data_dir

EARTHQUAKE_METHOD_CURVE = 'Curve Placement'
EARTHQUAKE_METHOD_RANDOM = 'Random Placement'
EARTHQUAKE_METHOD_OPTIONS = (EARTHQUAKE_METHOD_CURVE, EARTHQUAKE_METHOD_RANDOM)

SETTINGS_FILENAME = 'settings.json'

WALL_UPGRADE_THRESHOLD_M_DEFAULT = 3
WALL_UPGRADE_THRESHOLD_M_MAX = 20

RESERVE_BUILDERS_DEFAULT = 1
RESERVE_BUILDERS_MAX = 5

UPGRADE_ORDER_PRICIEST = 'priciest'
UPGRADE_ORDER_CHEAPEST = 'cheapest'
UPGRADE_ORDER_OPTIONS = (UPGRADE_ORDER_PRICIEST, UPGRADE_ORDER_CHEAPEST)

LOOT_MATCH_ANY = 'any'
LOOT_MATCH_ALL = 'all'
LOOT_MATCH_OPTIONS = (LOOT_MATCH_ANY, LOOT_MATCH_ALL)

MIN_GOLD_K_DEFAULT = 0
MIN_GOLD_K_MAX = 2500
MIN_ELIXIR_K_DEFAULT = 0
MIN_ELIXIR_K_MAX = 2500
MIN_DARK_ELIXIR_DEFAULT = 0
MIN_DARK_ELIXIR_MAX = 25000
MAX_NEXT_SKIPS_DEFAULT = 50
MAX_NEXT_SKIPS_MAX = 200

BATTLE_END_DELAY_DEFAULT = 20
BATTLE_END_DELAY_MAX = 180

CLAN_DONATE_TROOP_AUTO = 'auto'
CLAN_DONATE_TROOP_OPTIONS = (CLAN_DONATE_TROOP_AUTO, 'valkyries', 'sneaky goblins', 'super minions', 'edrags')
CLAN_DONATE_COUNT_DEFAULT = 0
CLAN_DONATE_COUNT_MAX = 10
CLAN_MIN_ELIXIR_K_DEFAULT = 500
CLAN_MIN_ELIXIR_K_MAX = 20000
CLAN_DONATE_INTERVAL_M_DEFAULT = 0
CLAN_DONATE_INTERVAL_M_MIN = 0
CLAN_DONATE_INTERVAL_M_MAX = 60
CLAN_REQUEST_INTERVAL_M_DEFAULT = 30
CLAN_REQUEST_INTERVAL_M_MIN = 5
CLAN_REQUEST_INTERVAL_M_MAX = 240

ATTACK_MIN_GOLD_K_DEFAULT = 500
ATTACK_MIN_ELIXIR_K_DEFAULT = 500
ATTACK_MIN_LOOT_K_MAX = 5000
ATTACK_MAX_SKIPS_DEFAULT = 0
ATTACK_MAX_SKIPS_MAX = 50


@dataclass
class ProfileSettings:
    earthquake_method: str = EARTHQUAKE_METHOD_CURVE
    wall_upgrade_threshold_m: int = WALL_UPGRADE_THRESHOLD_M_DEFAULT
    reserve_builders: int = RESERVE_BUILDERS_DEFAULT
    upgrade_order: str = UPGRADE_ORDER_PRICIEST

    # Clan assistance (v1.2.0)
    clan_dry_run: bool = True
    clan_chat_point: Optional[List[float]] = None
    clan_chat_point_aspect: Optional[str] = None
    clan_donate_troop: str = CLAN_DONATE_TROOP_AUTO
    clan_donate_count: int = CLAN_DONATE_COUNT_DEFAULT
    clan_min_elixir_k: int = CLAN_MIN_ELIXIR_K_DEFAULT
    clan_donate_interval_m: int = CLAN_DONATE_INTERVAL_M_DEFAULT
    clan_request_interval_m: int = CLAN_REQUEST_INTERVAL_M_DEFAULT

    # Upstream attack thresholds (v1.2.0)
    attack_min_gold_k: int = ATTACK_MIN_GOLD_K_DEFAULT
    attack_min_elixir_k: int = ATTACK_MIN_ELIXIR_K_DEFAULT
    attack_max_skips: int = ATTACK_MAX_SKIPS_DEFAULT

    # Matchmaking & Loot Filters (User features)
    min_gold_k: int = MIN_GOLD_K_DEFAULT
    min_elixir_k: int = MIN_ELIXIR_K_DEFAULT
    min_dark_elixir: int = MIN_DARK_ELIXIR_DEFAULT
    max_next_skips: int = MAX_NEXT_SKIPS_DEFAULT
    battle_end_delay_s: int = BATTLE_END_DELAY_DEFAULT
    loot_match_condition: str = LOOT_MATCH_ANY
    filter_dark_elixir: bool = False

    # Secondary Troop Deployment
    secondary_troop_template: str = ''
    secondary_troop_count: int = 12


def get_settings_path():
    dest = get_user_app_data_dir() / SETTINGS_FILENAME
    ensure_dir(dest.parent)
    return dest


def _normalize_earthquake_method(raw):
    if raw == EARTHQUAKE_METHOD_RANDOM or raw == EARTHQUAKE_METHOD_CURVE:
        return str(raw)
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s == 'random placement':
            return EARTHQUAKE_METHOD_RANDOM
        if s == 'curve placement':
            return EARTHQUAKE_METHOD_CURVE
    return EARTHQUAKE_METHOD_CURVE


def _normalize_wall_threshold_m(raw):
    """Millions of gold/elixir that trigger wall upgrades; 0 = only when storages are full."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return WALL_UPGRADE_THRESHOLD_M_DEFAULT
    return max(0, min(WALL_UPGRADE_THRESHOLD_M_MAX, value))


def _normalize_upgrade_order(raw):
    if isinstance(raw, str) and raw.strip().lower() in UPGRADE_ORDER_OPTIONS:
        return raw.strip().lower()
    return UPGRADE_ORDER_PRICIEST


def _normalize_reserve_builders(raw):
    """Builders the auto-upgrader must leave free (the wall flow spends through them).
    0 = every free builder may be used; walls-maxed accounts want 0."""
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return RESERVE_BUILDERS_DEFAULT
    return max(0, min(RESERVE_BUILDERS_MAX, value))


def _normalize_min_gold_k(raw):
    return _normalize_int(raw, MIN_GOLD_K_DEFAULT, 0, MIN_GOLD_K_MAX)


def _normalize_min_elixir_k(raw):
    return _normalize_int(raw, MIN_ELIXIR_K_DEFAULT, 0, MIN_ELIXIR_K_MAX)


def _normalize_min_dark_elixir(raw):
    return _normalize_int(raw, MIN_DARK_ELIXIR_DEFAULT, 0, MIN_DARK_ELIXIR_MAX)


def _normalize_max_next_skips(raw):
    return _normalize_int(raw, MAX_NEXT_SKIPS_DEFAULT, 1, MAX_NEXT_SKIPS_MAX)


def _normalize_battle_end_delay_s(raw):
    return _normalize_int(raw, BATTLE_END_DELAY_DEFAULT, 0, BATTLE_END_DELAY_MAX)


def _normalize_loot_match_condition(raw):
    if isinstance(raw, str) and raw.strip().lower() in LOOT_MATCH_OPTIONS:
        return raw.strip().lower()
    return LOOT_MATCH_ANY


def _normalize_clan_chat_point(raw):
    """``[fx, fy]`` fractions of the capture, or None when not calibrated."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        fx, fy = float(raw[0]), float(raw[1])
    except (TypeError, ValueError):
        return None
    if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
        return [fx, fy]
    return None


def _normalize_clan_chat_point_aspect(raw):
    from app.config import ASPECT_16_9, ASPECT_16_10
    if isinstance(raw, str) and raw.strip() in (ASPECT_16_9, ASPECT_16_10):
        return raw.strip()
    return None


def _normalize_clan_donate_troop(raw):
    if isinstance(raw, str) and raw.strip().lower() in CLAN_DONATE_TROOP_OPTIONS:
        return raw.strip().lower()
    return CLAN_DONATE_TROOP_AUTO


def _normalize_int(raw, default, low, high):
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def load_profile_settings():
    path = get_settings_path()
    if not path.is_file():
        return ProfileSettings()
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(raw, dict):
            return ProfileSettings()
        return ProfileSettings(
            earthquake_method=_normalize_earthquake_method(raw.get('earthquake_method')),
            wall_upgrade_threshold_m=_normalize_wall_threshold_m(raw.get('wall_upgrade_threshold_m', WALL_UPGRADE_THRESHOLD_M_DEFAULT)),
            reserve_builders=_normalize_reserve_builders(raw.get('reserve_builders', RESERVE_BUILDERS_DEFAULT)),
            upgrade_order=_normalize_upgrade_order(raw.get('upgrade_order', UPGRADE_ORDER_PRICIEST)),
            clan_dry_run=bool(raw.get('clan_dry_run', True)),
            clan_chat_point=_normalize_clan_chat_point(raw.get('clan_chat_point')),
            clan_chat_point_aspect=_normalize_clan_chat_point_aspect(raw.get('clan_chat_point_aspect')),
            clan_donate_troop=_normalize_clan_donate_troop(raw.get('clan_donate_troop')),
            clan_donate_count=_normalize_int(raw.get('clan_donate_count'), CLAN_DONATE_COUNT_DEFAULT, 0, CLAN_DONATE_COUNT_MAX),
            clan_min_elixir_k=_normalize_int(raw.get('clan_min_elixir_k'), CLAN_MIN_ELIXIR_K_DEFAULT, 0, CLAN_MIN_ELIXIR_K_MAX),
            clan_donate_interval_m=_normalize_int(raw.get('clan_donate_interval_m'), CLAN_DONATE_INTERVAL_M_DEFAULT, CLAN_DONATE_INTERVAL_M_MIN, CLAN_DONATE_INTERVAL_M_MAX),
            clan_request_interval_m=_normalize_int(raw.get('clan_request_interval_m'), CLAN_REQUEST_INTERVAL_M_DEFAULT, CLAN_REQUEST_INTERVAL_M_MIN, CLAN_REQUEST_INTERVAL_M_MAX),
            attack_min_gold_k=_normalize_int(raw.get('attack_min_gold_k', raw.get('min_gold_k')), ATTACK_MIN_GOLD_K_DEFAULT, 0, ATTACK_MIN_LOOT_K_MAX),
            attack_min_elixir_k=_normalize_int(raw.get('attack_min_elixir_k', raw.get('min_elixir_k')), ATTACK_MIN_ELIXIR_K_DEFAULT, 0, ATTACK_MIN_LOOT_K_MAX),
            attack_max_skips=_normalize_int(raw.get('attack_max_skips', raw.get('max_next_skips')), ATTACK_MAX_SKIPS_DEFAULT, 0, ATTACK_MAX_SKIPS_MAX),
            min_gold_k=_normalize_min_gold_k(raw.get('min_gold_k', raw.get('attack_min_gold_k', MIN_GOLD_K_DEFAULT))),
            min_elixir_k=_normalize_min_elixir_k(raw.get('min_elixir_k', raw.get('attack_min_elixir_k', MIN_ELIXIR_K_DEFAULT))),
            min_dark_elixir=_normalize_min_dark_elixir(raw.get('min_dark_elixir', MIN_DARK_ELIXIR_DEFAULT)),
            max_next_skips=_normalize_max_next_skips(raw.get('max_next_skips', raw.get('attack_max_skips', MAX_NEXT_SKIPS_DEFAULT))),
            battle_end_delay_s=_normalize_battle_end_delay_s(raw.get('battle_end_delay_s', BATTLE_END_DELAY_DEFAULT)),
            loot_match_condition=_normalize_loot_match_condition(raw.get('loot_match_condition', LOOT_MATCH_ANY)),
            filter_dark_elixir=bool(raw.get('filter_dark_elixir', False)),
            secondary_troop_template=str(raw.get('secondary_troop_template', '')),
            secondary_troop_count=_normalize_int(raw.get('secondary_troop_count', 12), 12, 1, 100),
        )
    except (json.JSONDecodeError, OSError):
        return ProfileSettings()


def save_profile_settings(settings: ProfileSettings):
    path = get_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = ProfileSettings(
        earthquake_method=_normalize_earthquake_method(settings.earthquake_method),
        wall_upgrade_threshold_m=_normalize_wall_threshold_m(getattr(settings, 'wall_upgrade_threshold_m', WALL_UPGRADE_THRESHOLD_M_DEFAULT)),
        reserve_builders=_normalize_reserve_builders(getattr(settings, 'reserve_builders', RESERVE_BUILDERS_DEFAULT)),
        upgrade_order=_normalize_upgrade_order(getattr(settings, 'upgrade_order', UPGRADE_ORDER_PRICIEST)),
        clan_dry_run=bool(getattr(settings, 'clan_dry_run', True)),
        clan_chat_point=_normalize_clan_chat_point(getattr(settings, 'clan_chat_point', None)),
        clan_chat_point_aspect=_normalize_clan_chat_point_aspect(getattr(settings, 'clan_chat_point_aspect', None)),
        clan_donate_troop=_normalize_clan_donate_troop(getattr(settings, 'clan_donate_troop', CLAN_DONATE_TROOP_AUTO)),
        clan_donate_count=_normalize_int(getattr(settings, 'clan_donate_count', CLAN_DONATE_COUNT_DEFAULT), CLAN_DONATE_COUNT_DEFAULT, 0, CLAN_DONATE_COUNT_MAX),
        clan_min_elixir_k=_normalize_int(getattr(settings, 'clan_min_elixir_k', CLAN_MIN_ELIXIR_K_DEFAULT), CLAN_MIN_ELIXIR_K_DEFAULT, 0, CLAN_MIN_ELIXIR_K_MAX),
        clan_donate_interval_m=_normalize_int(getattr(settings, 'clan_donate_interval_m', CLAN_DONATE_INTERVAL_M_DEFAULT), CLAN_DONATE_INTERVAL_M_DEFAULT, CLAN_DONATE_INTERVAL_M_MIN, CLAN_DONATE_INTERVAL_M_MAX),
        clan_request_interval_m=_normalize_int(getattr(settings, 'clan_request_interval_m', CLAN_REQUEST_INTERVAL_M_DEFAULT), CLAN_REQUEST_INTERVAL_M_DEFAULT, CLAN_REQUEST_INTERVAL_M_MIN, CLAN_REQUEST_INTERVAL_M_MAX),
        attack_min_gold_k=_normalize_int(getattr(settings, 'attack_min_gold_k', getattr(settings, 'min_gold_k', ATTACK_MIN_GOLD_K_DEFAULT)), ATTACK_MIN_GOLD_K_DEFAULT, 0, ATTACK_MIN_LOOT_K_MAX),
        attack_min_elixir_k=_normalize_int(getattr(settings, 'attack_min_elixir_k', getattr(settings, 'min_elixir_k', ATTACK_MIN_ELIXIR_K_DEFAULT)), ATTACK_MIN_ELIXIR_K_DEFAULT, 0, ATTACK_MIN_LOOT_K_MAX),
        attack_max_skips=_normalize_int(getattr(settings, 'attack_max_skips', getattr(settings, 'max_next_skips', ATTACK_MAX_SKIPS_DEFAULT)), ATTACK_MAX_SKIPS_DEFAULT, 0, ATTACK_MAX_SKIPS_MAX),
        min_gold_k=_normalize_min_gold_k(getattr(settings, 'min_gold_k', getattr(settings, 'attack_min_gold_k', MIN_GOLD_K_DEFAULT))),
        min_elixir_k=_normalize_min_elixir_k(getattr(settings, 'min_elixir_k', getattr(settings, 'attack_min_elixir_k', MIN_ELIXIR_K_DEFAULT))),
        min_dark_elixir=_normalize_min_dark_elixir(getattr(settings, 'min_dark_elixir', MIN_DARK_ELIXIR_DEFAULT)),
        max_next_skips=_normalize_max_next_skips(getattr(settings, 'max_next_skips', getattr(settings, 'attack_max_skips', MAX_NEXT_SKIPS_DEFAULT))),
        battle_end_delay_s=_normalize_battle_end_delay_s(getattr(settings, 'battle_end_delay_s', BATTLE_END_DELAY_DEFAULT)),
        loot_match_condition=_normalize_loot_match_condition(getattr(settings, 'loot_match_condition', LOOT_MATCH_ANY)),
        filter_dark_elixir=bool(getattr(settings, 'filter_dark_elixir', False)),
        secondary_troop_template=str(getattr(settings, 'secondary_troop_template', '')),
        secondary_troop_count=_normalize_int(getattr(settings, 'secondary_troop_count', 12), 12, 1, 100),
    )
    payload = asdict(normalized)
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
