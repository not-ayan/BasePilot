import time
from app.core.battle_rewards import BattleRewards
from app.core.ui_navigation import find_navigation_fallback, find_ui_label, is_village_hud
import random
import threading
import cv2
import numpy as np
from typing import Callable, List, Optional, Tuple
from app.config import ASPECT_16_10, ASPECT_16_9, Config
from app.core.clan import ClanAssistant, ClanOptions, missing_templates
from app.core.loot_filter import TEMPLATE_NEXT_BASE, LootFilter, combine_reads, meets, read_enemy_loot
from app.core.loot_tracker import LootLedger, UNKNOWN, corroborate_results, read_raid_result, read_raid_bonus
from app.core.strategies import AttackStrategy, EdragStrategy, TroopSpamStrategy, _EDRAG_DELAY
from app.core.upgrader import AUTO_UPGRADE_MODES, LIVE_UPGRADE_MODES, MODE_OFF, UpgradeAdvisor
from app.core.research import ResearchAdvisor
from app.core.upgrade_menu import detect_build_menu, find_wall_card_in_panel, is_wall_row, parse_builder_menu
from app.core.ui_navigation import find_profile_button, find_settings_button
from app.core.village_state import read_hud_resources_stable, read_hud_triplet_stable, read_village_state, read_village_state_stable
from app.services.input import InputService
from app.services.loot_ocr import LootOCR
from app.services.vision import BOTTOM_HALF_BOT_TEMPLATES, TOP_HALF_BOT_TEMPLATES, VisionService
from app.services.window import WindowService
from app.utils.common import get_template_path, get_user_app_data_dir
from app.utils.logger import setup_logger
from app.utils.player_list_store import PlayerEntry
from app.utils.profile_settings_store import EARTHQUAKE_METHOD_CURVE
logger = setup_logger('BotCore')
_HOME_VILLAGE_BUILDER_TEMPLATES = ('builder.png', 'gbuilder.png')
_WALL_OCR_RETRY_DRAG_BASELINE: dict[(str, tuple[(tuple[(int, int)], tuple[(int, int)])])] = {ASPECT_16_9: ((1300, 280), (1300, 830)), ASPECT_16_10: ((1300, 280), (1300, 980))}
_BB_BABY_DRAGON_RECLICK_WAIT = 10
_BB_RETURN_HOME_TEMPLATE = 'breturnhome.png'
_BB_RETURN_HOME_TEMPLATE_1080P = 'breturnhome1920.png'
_BB_1080P_CAPTURE_SIZE = (1920, 1080)
_BB_1080P_SIZE_TOLERANCE = 40
_BB_TEMPLATE_SUPPRESS_PAD = 0.1
_BB_FULL_ELIXIR_CART_TEMPLATES = ('fullecart.png', 'fullecart2.png', 'fullecart3.png')
_BB_COLLECT_TEMPLATE = 'collect.png'
_BB_STAR_BONUS_TEMPLATE = 'bstar.png'
_BB_BATTLE_STAR_TEMPLATE = 'bbstar.png'
_BB_BATTLE_MACHINE_TEMPLATE = 'battlemachine.png'
_BB_FLYING_MACHINE_TEMPLATE = 'flyingmachine.png'
_BB_GOLD_PRIORITISE_MIN_STARS = 2
_BB_RETURN_HOME_END_BATTLE_RETRIES = 5
_STAR_BONUS_THRESHOLD = 0.75
_TROOP_FAILURE_LIMIT = 4
_TROOP_RETRY_WAIT_SECONDS = 15
_RELOAD_GRACE_SECONDS = 180
_WALL_BATCH_MAX_ADDS = 15
_WALL_MENU_SCROLL_STEPS = 30
_WALL_MENU_BOTTOM_DIFF = 4.0
_WALL_MENU_OPEN_SECONDS = 0.25
_WALL_MENU_WHEEL_CLICKS = 2
_WALL_ROW_STABLE_TOL = 30
_VILLAGE_ZOOM_OUT_CLICKS = 20
_AUTO_UPGRADE_SCAN_INTERVAL_SECONDS = 600
_IDLE_RECHECK_SECONDS = 300
_CLAN_UNCALIBRATED_BACKOFF_SECONDS = 3600
_CLAN_CLOCK_NEVER = float('-inf')
_NEXT_CLEAR_POLLS = 8
_NEXT_SETTLE_SECONDS = 1.0
_LOOT_READ_POLLS = 6
_LOOT_READ_SAMPLES = 3
_WALL_POPUP_SETTLE_POLLS = 6
_WALL_REMOVE_ATTEMPTS = 2
_WALL_ADD_ATTEMPTS = 3
_WALL_POPUP_ANIMATION_SECONDS = 0.6
_WALL_ADD_CLICK_PAUSE = 0.9
_WALL_COST_CHANGE_DIFF = 0.5
_WALL_MENU_SCROLL_BASELINE: dict[(str, tuple[(int, int)])] = {ASPECT_16_9: (1305, 605), ASPECT_16_10: (1305, 672)}

def _dump_debug_frame(frame, prefix):
    """Save a frame to the debug dir; returns the path or None. Never raises."""
    if frame is None:
        return None
    try:
        import cv2 as _cv2
        from app.utils.common import get_user_app_data_dir
        dbg = (get_user_app_data_dir() / 'debug')
        dbg.mkdir(parents=True, exist_ok=True)
        path = (dbg / f"{prefix}_{int(time.time())}.jpg")
        _cv2.imwrite(str(path), frame, [_cv2.IMWRITE_JPEG_QUALITY, 88])
        logger.info('Debug frame saved to %s', path)
        return path
    except Exception:
        logger.debug('Debug frame dump failed', exc_info=True)
        return None

class Bot:
    """Main Bot Logic."""
    def __init__(self):
        self.config = Config()
        self.window = WindowService()
        self.stop_event = threading.Event()
        self.input = InputService(self.window, self.stop_event)
        self.vision = VisionService()
        self._battle_rewards = BattleRewards(self.window, self.input, self.stop_event)
        self.loot_ocr = LootOCR()
        self.running = False
        self._earthquake_method = EARTHQUAKE_METHOD_CURVE
        self._loot_ledger = None
        self._inventory_prev = None
        self._loot_session_start_mono = 0
        self._loot_callback = None

    def start(self, method, run_time_minutes, star_bonus=False, status_callback=None, loot_callback=None, multi_run_players=None, ranked_fill=False, upgrade_walls=False, earthquake_method=EARTHQUAKE_METHOD_CURVE, builder_base=False, loot_prioritise='both', wall_upgrade_threshold=0, auto_upgrade=MODE_OFF, reserve_builders=1, state_callback=None, upgrade_order=None, clan_options=None, loot_filter=None, min_gold=0, min_elixir=0, min_dark_elixir=0, max_next_skips=50, battle_end_delay=20, loot_match_condition='any', secondary_troop_template='', secondary_troop_count=12, laptop_wall_mode=False):
        """Starts the bot loop. With ``multi_run_players``, runs a full session per enabled player.
    ``run_time_minutes <= 0`` (single Home Village runs only) means UNLIMITED — farm,
    upgrade and idle until the user stops the bot ("run until maxed")."""
        self._status_callback = status_callback
        self._loot_callback = loot_callback
        self._state_callback = state_callback
        self._earthquake_method = earthquake_method
        if not self.window.find_window():
            raise RuntimeError('Clash of Clans window not found. Please ensure the game is open.')
        self._builder_base = builder_base
        self._reset_loot_session()
        self._emit_loot_update()
        self.running = True
        self.stop_event.clear()
        unlimited = ((not star_bonus) and multi_run_players is None and (not builder_base) and int((run_time_minutes or 0)) <= 0)
        duration = 0 if unlimited else (max(1, int(run_time_minutes)) * 60)
        mr = multi_run_players is not None
        self._loot_prioritise = loot_prioritise
        self._wall_upgrade_threshold = max(0, int((wall_upgrade_threshold or 0)))
        self._auto_upgrade_mode = auto_upgrade if auto_upgrade in AUTO_UPGRADE_MODES else MODE_OFF
        self._auto_upgrade_last_scan = 0
        self._upgrade_retry_pending = False
        self._reserve_builders = max(0, int((reserve_builders or 0)))
        self._upgrade_order = upgrade_order
        self._advisor = None
        self._research_advisor = None
        self._clan_options = clan_options if clan_options is not None else ClanOptions()
        self._loot_filter = loot_filter if loot_filter is not None else LootFilter()
        self._loot_filter_off = False
        self._bases_skipped = 0
        self._clan = None
        self._clan_last_donate = _CLAN_CLOCK_NEVER
        self._clan_last_request = _CLAN_CLOCK_NEVER
        self._min_gold = max(0, int(min_gold or 0))
        self._min_elixir = max(0, int(min_elixir or 0))
        self._min_dark_elixir = max(0, int(min_dark_elixir or 0))
        self._max_next_skips = max(1, int(max_next_skips or 50))
        self._battle_end_delay = max(0, int(battle_end_delay if battle_end_delay is not None else 20))
        self._loot_match_condition = str(loot_match_condition or 'any').strip().lower()
        self._secondary_troop_template = str(secondary_troop_template or '').strip()
        self._secondary_troop_count = max(1, min(100, int(secondary_troop_count or 12)))
        self._laptop_wall_mode = bool(laptop_wall_mode)
        logger.info(f"Bot started. Method: {method}, Time: {'unlimited' if unlimited else f'{run_time_minutes}m'}, StarBonus: {star_bonus}, MultiRun: {mr}, RankedFill: {ranked_fill}, UpgradeWalls: {upgrade_walls}, LaptopWalls: {self._laptop_wall_mode}, WallThreshold: {self._wall_upgrade_threshold}, AutoUpgrade: {self._auto_upgrade_mode}, ReserveBuilders: {self._reserve_builders}, MinGold: {self._min_gold:,}, MinElixir: {self._min_elixir:,}, MinDE: {self._min_dark_elixir:,}, MaxSkips: {self._max_next_skips}, MatchMode: {self._loot_match_condition}, Delay: {self._battle_end_delay}s, Earthquake: {earthquake_method}, BuilderBase: {builder_base}, LootPrioritise: {loot_prioritise}, ClanDonate: {self._clan_options.donate}, ClanRequest: {self._clan_options.request}, ClanDryRun: {self._clan_options.dry_run}, LootFilter: {self._loot_filter.summary() if self._loot_filter.enabled else 'off'}")
        try:
            if multi_run_players is not None:
                self._ensure_correct_village(builder_base=False)
                queue = [p for p in multi_run_players if p.enabled]
                if not queue:
                    raise RuntimeError('Multi-run: no players marked Run')
                for player in queue:
                    self._check_stop()
                    self._switch_account_and_load_home(player.name)
                    self._clan_last_donate = _CLAN_CLOCK_NEVER
                    self._clan_last_request = _CLAN_CLOCK_NEVER
                    self._check_stop()
                    self._run_loop(method, duration, star_bonus, ranked_fill, upgrade_walls)
                    self._check_stop()
                    self._multi_run_builder_base_after_session()
                    self._check_stop()
                    continue
            elif self._builder_base:
                self._ensure_correct_village(builder_base=True)
                self._run_builder_base_loop(duration, star_bonus=star_bonus)
            else:
                self._ensure_correct_village(builder_base=False)
                self._run_loop(method, duration, star_bonus, ranked_fill, upgrade_walls)
            self._finish_unread_raid('session ended before a result could be recorded')
            self.running = False
            self._earthquake_method = EARTHQUAKE_METHOD_CURVE
            logger.info('Bot stopped.')
        except InterruptedError:
            logger.info('Bot stopped by user.')
        except Exception as e:
            logger.error(f"Bot crashed: {e}", exc_info=True)
            raise

    def stop(self):
        """Signals the bot to stop."""
        self.running = False
        self.stop_event.set()

    def _reset_loot_session(self):
        """Start a fresh raid ledger; inventory is a separate observation."""
        self._loot_ledger = LootLedger((get_user_app_data_dir() / 'loot_history'))
        self._loot_session_start_mono = time.monotonic()
        self._loot_account = None
        self._inventory_prev = None
        self._last_hud_triplet = None
        self._gold_pinned = False
        self._elixir_pinned = False

    def _emit_loot_update(self):
        ledger = getattr(self, '_loot_ledger', None)
        cb = getattr(self, '_loot_callback', None)
        if cb:
            elapsed = max(0, (time.monotonic() - float(self._loot_session_start_mono)))
            totals = tuple(ledger.totals) if ledger is not None else (0, 0, 0)
            cb(*(totals + (elapsed,)))
        if ledger is not None:
            self._emit_state(raid_loot=dict(ledger.summary(), supported=(not getattr(self, '_builder_base', False))))
            return None

    def _begin_raid(self, ranked=False):
        ledger = getattr(self, '_loot_ledger', None)
        if ledger is not None:
            ledger.begin(mode='ranked' if ranked else 'farming', account=getattr(self, '_loot_account', None))
            self._emit_loot_update()
            return None

    def _finish_unread_raid(self, reason):
        ledger = getattr(self, '_loot_ledger', None)
        if ledger is not None:
            if ledger.finish(reason=reason):
                self._emit_loot_update()
                return None
            return None

    def _record_raid_result(self, first_frame):
        ledger = getattr(self, '_loot_ledger', None)
        if (ledger is None or ledger.pending is None or getattr(self, '_builder_base', False)):
            return None
        reads, bonus_reads = [], []
        amounts = bonus = UNKNOWN
        frame = first_frame
        interrupted = False
        for attempt in range(4):
            if self.stop_event.is_set():
                interrupted = True
                break
            if attempt:
                if self.stop_event.wait(0.2):
                    interrupted = True
                    break
                frame = self.window.screenshot()
            try:
                read = read_raid_result(frame, self.vision)
            except Exception:
                logger.debug('Raid result reader failed; keeping the read unknown', exc_info=True)
                read = None
            try:
                bonus_read = read_raid_bonus(frame, self.vision) if read is not None else None
            except Exception:
                logger.debug('League bonus reader failed; keeping that component unknown', exc_info=True)
                bonus_read = None
            reads.append(read)
            bonus_reads.append(bonus_read)
            amounts = corroborate_results(reads)
            bonus = corroborate_results(bonus_reads)
            if len(reads) >= 2:
                if reads[-1] is None and reads[-2] is None:
                    break
                if (
                    reads[-1] is not None
                    and reads[-1] == reads[-2]
                    and bonus_reads[-1] == bonus_reads[-2]
                    and all((v is None or a is not None) for v, a in zip(reads[-1], amounts))
                    and all((v is None or b is not None) for v, b in zip(bonus_reads[-1] or UNKNOWN, bonus))
                ):
                    break
        reason = 'result read interrupted' if interrupted else 'battle result'
        if ledger.finish(amounts, bonus=bonus, reason=reason):
            self._emit_loot_update()
        if interrupted:
            raise InterruptedError('Bot stopped by user')

    def _refresh_home_resources(self, *, max_cache_age=0.0):
        """Refresh spendable inventory and cap detection; never add raid earnings."""
        triplet = None
        if max_cache_age > 0:
            cached = getattr(self, '_recent_hud_read', None)
            if cached is not None and (time.monotonic() - cached[0]) <= max_cache_age:
                triplet = cached[1]
        if triplet is None:
            triplet = self._read_hud_triplet_stable()
        if triplet is None:
            self._last_hud_triplet = None
            self._gold_pinned = self._elixir_pinned = False
            self._emit_state(storages='unreadable')
            return None
        self._recent_hud_read = (time.monotonic(), triplet)
        previous = getattr(self, '_inventory_prev', None)
        self._gold_pinned = previous is not None and triplet[0] == previous[0]
        self._elixir_pinned = previous is not None and triplet[1] == previous[1]
        self._inventory_prev = self._last_hud_triplet = triplet
        ledger = getattr(self, '_loot_ledger', None)
        if ledger is not None:
            ledger.record_inventory(triplet, account=getattr(self, '_loot_account', None))
        self._emit_state(storages=' / '.join((self._fmt_resource(value) for value in triplet)))

    def _check_stop(self):
        if self.stop_event.is_set():
            raise InterruptedError('Bot stopped by user')

    def _update_config_size(self, frame):
        """Reload aspect profile if screenshot size implies a different template folder."""
        self.config.set_target_size_from_frame(frame)

    def _scroll_point(self):
        """Scroll anchor in authoring space [1000,1000]; scaled to current capture."""
        x, y = self.config.scale_point([1000, 1000])
        return (x, y)

    def _nudge_view_to_reveal_attack(self):
        """Click ``empty`` (``data.json``) and scroll at anchor to nudge village until Attack is findable."""
        self.input.click(*self.config.get_point('empty'), pause=0.15)
        self.input.scroll(*self._scroll_point(), 5)

    def _find_home_village_builder(self, frame, region):
        for name in _HOME_VILLAGE_BUILDER_TEMPLATES:
            x, y = self.vision.find_template(frame, name, region=region)
            if not x:
                continue
            return (x, y)
        return (None, None)

    def _wall_menu_drag_to_bottom(self):
        """Drag the builder upgrade list to its bottom so ``Wall`` (list end) is revealed.

    Touch-style swipe up: click low in the list, drag to the top, release — the reverse of
    the old wheel scroll. Baseline coords are scaled via :meth:`Config.scale_point`. Dragging
    past the bottom is a harmless no-op, so this can be called repeatedly.
    """
        pair = _WALL_OCR_RETRY_DRAG_BASELINE.get(self.config.aspect_key)
        if pair is None:
            logger.warning('wall menu drag: unknown aspect %r; skipping drag', self.config.aspect_key)
            return None
        top_ref, bottom_ref = pair
        top = self.config.scale_point([top_ref[0], top_ref[1]])
        bottom = self.config.scale_point([bottom_ref[0], bottom_ref[1]])
        x_top, y_top = int(top[0]), int(top[1])
        x_bot, y_bot = int(bottom[0]), int(bottom[1])
        self.input.move(x_bot, y_bot)
        self.input.mouse_down(x_bot, y_bot)
        try:
            self.input.human_move(x_bot, y_bot, x_top, y_top, duration=0.5)
            self.input.mouse_up(x_top, y_top)
        except:
            self.input.mouse_up(x_top, y_top)
        else:
            return None

    def _wall_menu_drag_retry_nudge(self):
        """Vertical drag in the builder list when ``wall`` OCR misses (~0.5s eased move + hold pause)."""
        pair = _WALL_OCR_RETRY_DRAG_BASELINE.get(self.config.aspect_key)
        if pair is None:
            logger.warning('wall OCR retry drag: unknown aspect %r; skipping drag', self.config.aspect_key)
            return None
        p1_ref, p2_ref = pair
        p1 = self.config.scale_point([p1_ref[0], p1_ref[1]])
        p2 = self.config.scale_point([p2_ref[0], p2_ref[1]])
        x1, y1 = int(p1[0]), int(p1[1])
        x2, y2 = int(p2[0]), int(p2[1])
        self.input.move(x1, y1)
        self.input.mouse_down(x1, y1)
        try:
            self.input.human_move(x1, y1, x2, y2, duration=0.5)
            if self.stop_event.wait(0.3):
                self.input.mouse_up(x2, y2)
                return None
            self.input.mouse_up(x2, y2)
        except:
            self.input.mouse_up(x2, y2)
        else:
            return None

    def _find_wall_row_once(self):
        """One fresh screenshot → Wall label OCR, both polarities (dark popup text first).

    Returns ``(frame, point)``; the frame comes back so the caller can tell a list
    that is still travelling from one that has hit its bottom without paying for a
    second capture.
    """
        frame = self.window.screenshot()
        if frame is None:
            return (None, None)
        self._update_config_size(frame)
        layout = detect_build_menu(frame)
        if layout is not None:
            return (frame, find_wall_card_in_panel(frame, layout))
        for white in (False, True):
            pt = VisionService.find_wall_labels_top_center_ocr(frame, white_text=white, cc_filter_blobs=False)
            if not pt:
                continue
            return (frame, pt)
        return (frame, None)

    def _wall_menu_signature(self, frame):
        """A thumbnail of the builder-menu ROI, for telling "the list moved" from "the
    list is at its end". None when there is no frame.

    The same ROI the row OCR reads, so no new geometry: the village animating behind
    the translucent popup is the only thing that changes once the list has stopped,
    and that is worth about 1.5 in mean abs difference against 10-24 for a nudge.
    """
        if frame is None:
            return None
        h, w = frame.shape[:2]
        layout = detect_build_menu(frame)
        if layout is not None:
            rx = min((card[0] for card in layout.cards))
            ry = min((card[1] for card in layout.cards))
            rw = (max(((card[0] + card[2]) for card in layout.cards)) - rx)
            rh = (max(((card[1] + card[3]) for card in layout.cards)) - ry)
        else:
            rx, ry, rw, rh = VisionService.top_middle_square_roi(w, h)
        roi = frame[ry:(ry + rh), rx:(rx + rw)]
        if not roi.size:
            return None
        return cv2.resize(roi, (48, 48)).astype(np.int16)

    def _wall_menu_scroll_point(self):
        """Wheel target inside the builder popup body (authoring space, per aspect)."""
        advisor = getattr(self, '_advisor', None)
        if advisor is not None and advisor._menu_scroll_point is not None:
            return advisor._menu_scroll_point
        ref = _WALL_MENU_SCROLL_BASELINE.get(self.config.aspect_key)
        if ref is None:
            ref = _WALL_MENU_SCROLL_BASELINE[ASPECT_16_10]
        x, y = self.config.scale_point([ref[0], ref[1]])
        return (int(x), int(y))

    def _should_upgrade_walls(self):
        """True when a wall pass is worth what it costs.

    A pass is expensive: it opens the builder menu, OCR-scrolls to find the Wall row,
    batches walls and confirms — far longer than a raid cycle. So the threshold the
    user set (*Settings → Wall upgrade threshold*) is the gate, and the HUD numbers
    decide against it.

    A full-storage icon on its own is NOT enough to spend that time: those fire from
    ~85% of a storage and say nothing about what a wall costs. The icons only stand
    in when the HUD cannot be read, and when the threshold is 0 — which the UI
    defines as "only upgrade when storages are full".
    """
        frame = self.window.screenshot()
        if frame is None:
            return False
        self._update_config_size(frame)
        gx, _gy = VisionService.find_active_hgoldfull(frame)
        ex, _ey = VisionService.find_active_helixirfull(frame)
        icons_full = gx is not None or ex is not None
        threshold = int((getattr(self, '_wall_upgrade_threshold', 0) or 0))
        if threshold <= 0:
            if icons_full:
                logger.info('Wall upgrades: full-storage icon detected (threshold is 0)')
            return icons_full
        triplet = self._read_hud_triplet_stable()
        if triplet is None:
            def _cap():
                f = self.window.screenshot()
                if f is not None and f.size:
                    self._update_config_size(f)
                return f
            partial = read_hud_resources_stable(_cap, self.stop_event.wait)
            if partial is not None:
                gold, elixir = (partial[0] or 0), (partial[1] or 0)
                if partial[0] is not None and partial[1] is not None and partial[2] is not None:
                    self._recent_hud_read = (time.monotonic(), partial)
                if gold >= threshold or elixir >= threshold:
                    logger.info('Wall upgrades: loot gold=%s elixir=%s reached threshold %s', gold, elixir, threshold)
                    return True
                if partial[0] is not None and partial[1] is not None:
                    logger.info('Wall upgrades: gold=%s elixir=%s below threshold %s — skipping the pass%s', gold, elixir, threshold, ' (full-storage icon ignored)' if icons_full else '')
                    return False
            if icons_full:
                logger.info('Wall upgrades: HUD unreadable but a full-storage icon shows — running the pass')
            return icons_full
        self._recent_hud_read = (time.monotonic(), triplet)
        gold, elixir, _dark = triplet
        if gold >= threshold or elixir >= threshold:
            logger.info('Wall upgrades: loot gold=%s elixir=%s reached threshold %s', gold, elixir, threshold)
            return True
        logger.info('Wall upgrades: gold=%s elixir=%s below threshold %s — skipping the pass%s', gold, elixir, threshold, ' (full-storage icon ignored)' if icons_full else '')
        return False

    def _zoom_out_village(self, clicks=_VILLAGE_ZOOM_OUT_CLICKS):
        """Zoom the village camera back out after selecting/upgrading a wall or building."""
        stop_ev = getattr(self, 'stop_event', None)
        if stop_ev is not None and stop_ev.is_set():
            return None
        pt = self._scroll_point()
        self.input.scroll(*pt, clicks)
        logger.debug('Zoomed out village (%d wheel step(s)) at %s', clicks, pt)

    def _deselect_wall_ui(self, *, zoom_out=False):
        """Tap empty ground to close the wall selection bar / open Build panel. The wall
    bar has no X button — while it is open, the first tap deselects the wall and a
    second tap closes any panel behind it so Attack is visible again."""
        self._dismiss_open_popup()
        empty = self.config.get_point('empty')
        self.input.click(*empty, pause=0.25)
        frame = self.window.screenshot()
        if frame is not None:
            self._update_config_size(frame)
            if self.vision.find_template(frame, 'attack.png', threshold=0.70, region=VisionService.bottom_half_region(frame))[0] is None:
                self.input.click(*empty, pause=0.25)
        if zoom_out:
            self._zoom_out_village()

    def _maybe_upgrade_walls(self, upgrade_walls):
        """Upgrade walls on home when enabled and loot is high enough (threshold or full storages)."""
        if (not upgrade_walls or not self._should_upgrade_walls()):
            return None
        cb = getattr(self, '_status_callback', None)
        if cb:
            cb('Upgrading walls...')
        self._refresh_home_resources(max_cache_age=6.0)
        for _ in range(2):
            self._check_stop()
            self._upgrade_walls()

    def _maybe_auto_research(self, force=False):
        mode = getattr(self, '_auto_upgrade_mode', MODE_OFF)
        if mode == MODE_OFF:
            return None
        try:
            self._check_stop()
            if getattr(self, '_research_advisor', None) is None:
                self._research_advisor = ResearchAdvisor(self.window, self.input, self.vision, self.config, self.stop_event)
            result = self._research_advisor.run_pass(mode, force=force)
            if result is not None:
                logger.info('Laboratory: %s', result.note)
                cb = getattr(self, '_status_callback', None)
                if cb:
                    cb(('Laboratory: ' + result.note))
                self._emit_state(note=result.note, lab=result.lab)
            return result
        except InterruptedError:
            raise
        except Exception:
            logger.warning('Laboratory check failed; research deferred', exc_info=True)
            return None

    def _maybe_auto_upgrade(self, force=False):
        """Spend across free builders, refreshing budgets instead of full scans."""
        mode = getattr(self, '_auto_upgrade_mode', MODE_OFF)
        if mode == MODE_OFF:
            return None
        now = time.monotonic()
        live = mode in LIVE_UPGRADE_MODES
        if not live and not force and (now - getattr(self, '_auto_upgrade_last_scan', 0)) < _AUTO_UPGRADE_SCAN_INTERVAL_SECONDS:
            return None
        self._auto_upgrade_last_scan = now
        self._upgrade_retry_pending = False
        latest = None
        retries = 0
        try:
            if getattr(self, '_advisor', None) is None:
                self._advisor = UpgradeAdvisor(self.window, self.input, self.vision, self.config, self.stop_event)
            for _attempt in range(12 if live else 1):
                self._check_stop()
                latest = self._advisor.run_pass(mode, reserve_builders=getattr(self, '_reserve_builders', 1), order=getattr(self, '_upgrade_order', None))
                cb = getattr(self, '_status_callback', None)
                if cb and latest is not None:
                    cb(('Upgrades: ' + latest.note))
                if latest:
                    self._emit_state(note=latest.note, builders=latest.scan.chip if latest.scan else None)
                if not live or latest is None:
                    return latest
                if latest.retryable:
                    retries += 1
                    if retries >= 3:
                        self._upgrade_retry_pending = True
                        return latest
                    if self.stop_event.wait(0.6):
                        self._check_stop()
                else:
                    retries = 0
                    if latest.pick is not None:
                        continue
                    if latest.collecting:
                        continue
                    return latest
        except InterruptedError:
            raise
        except Exception:
            self._upgrade_retry_pending = live
            logger.warning('Auto-upgrade pass failed; waiting before another attack', exc_info=True)
            return latest
        self._upgrade_retry_pending = True
        return latest

    def _clan_assistant(self):
        """The session's single ClanAssistant (holds the failure counter that
    disables the feature on a mis-calibrated screen)."""
        if getattr(self, '_clan', None) is None:
            self._clan = ClanAssistant(self.window, self.input, self.vision, self.config, self.stop_event, self._clan_options, status_callback=getattr(self, '_status_callback', None))
        return self._clan

    def _clan_elixir_ok(self, opts):
        """True when there is enough elixir on the HUD to be giving troops away.

    Read before the clan menu is opened — the menu covers the HUD, and a donation
    the user cannot afford to replace is worse than a late one.

    An unreadable HUD does NOT block donating: this is a courtesy floor, not a
    spend guard (nothing here can spend anything), and the reading needs OCR, which
    is absent on installs without Tesseract. It is logged either way.
    """
        floor = int((getattr(opts, 'min_elixir', 0) or 0))
        if floor <= 0:
            return True
        triplet = self._read_hud_triplet_stable()
        if triplet is None:
            logger.info('Clan assist: no trustworthy HUD reading — donating without the elixir check (the bars animate for a second or two after a raid; earlier lines say if a reading was rejected)')
            return True
        elixir = triplet[1]
        if elixir >= floor:
            return True
        logger.info('Clan assist: elixir %s is below the %s floor — skipping donations this pass', elixir, floor)
        cb = getattr(self, '_status_callback', None)
        if cb:
            cb(f"Clan: elixir {self._fmt_resource(elixir)} below {self._fmt_resource(floor)} — not donating yet")
        return False

    def _maybe_clan_assist(self):
        """Interval-gated clan chat visit: donate to open requests, ask for
    reinforcements. Home Village only, and called from the home screen — the chat
    panel would swallow the Attack tap if it were opened any later.

    Donations and requests are independent clocks (troops are asked for far less
    often than clanmates ask for them), but a pass that is due on either clock
    opens the chat once and does both errands that are due. Like the upgrade pass,
    a failure here must never take down the farm loop."""
        opts = getattr(self, '_clan_options', None)
        if (opts is None or not opts.enabled or getattr(self, '_builder_base', False)):
            return None
        now = time.monotonic()
        donate_due = (opts.donate and (opts.donate_interval_s <= 0 or (now - getattr(self, '_clan_last_donate', _CLAN_CLOCK_NEVER)) >= opts.donate_interval_s))
        request_due = (opts.request and (now - getattr(self, '_clan_last_request', _CLAN_CLOCK_NEVER)) >= opts.request_interval_s)
        if not donate_due and not request_due:
            return None
        missing = missing_templates(donate=donate_due, request=request_due, donate_troop=opts.donate_troop, have_chat_point=opts.chat_point is not None)
        if missing:
            self._clan_last_donate = now + _CLAN_UNCALIBRATED_BACKOFF_SECONDS
            self._clan_last_request = now + _CLAN_UNCALIBRATED_BACKOFF_SECONDS
            msg = f"Clan assist: missing template(s) {', '.join(missing)} — capture them in Settings → Clan assist."
            logger.warning(msg)
            cb = getattr(self, '_status_callback', None)
            if cb:
                cb(msg)
            return None
        if donate_due and not self._clan_elixir_ok(opts):
            donate_due = False
            self._clan_last_donate = now
            if not request_due:
                return None
        try:
            assistant = self._clan_assistant()
            if assistant.disabled:
                return None
            cb = getattr(self, '_status_callback', None)
            if cb:
                cb('Clan chat: donating...' if donate_due else 'Clan chat: requesting troops...')
            result = assistant.run_pass(donate=donate_due, request=request_due)
            if result.opened:
                if donate_due:
                    self._clan_last_donate = now
                if request_due:
                    self._clan_last_request = now
            if cb:
                cb(f"Clan: {result.note}")
            return result
        except InterruptedError:
            raise
        except Exception:
            logger.warning('Clan assist pass failed; continuing farm loop', exc_info=True)
            return None

    def _emit_state(self, state=None, builders=None, lab=None, storages=None, note=None, skipped=None, raid_loot=None):
        """Push a live-state update to the UI panel (best-effort, never raises)."""
        cb = getattr(self, '_state_callback', None)
        if not cb:
            return None
        try:
            cb({'state': state, 'builders': builders, 'lab': lab, 'storages': storages, 'note': note, 'skipped': skipped, 'raid_loot': raid_loot})
        except Exception:
            logger.debug('State callback failed', exc_info=True)

    def _read_state_stable(self, attempts=3):
        def _capture():
            frame = self.window.screenshot()
            if frame is not None and frame.size:
                self._update_config_size(frame)
            return frame

        return read_village_state_stable(_capture, self.stop_event.wait, attempts)

    def _read_hud_triplet_stable(self):
        def _capture():
            frame = self.window.screenshot()
            if frame is not None and frame.size:
                self._update_config_size(frame)
            return frame

        return read_hud_triplet_stable(_capture, self.stop_event.wait)

    @staticmethod
    def _fmt_resource(value):
        try:
            value = int(value or 0)
        except (ValueError, TypeError):
            return "0"
        if value >= 1000000:
            return f"{(value / 1000000):.1f}M"
        if value >= 10000:
            return f"{(value / 1000):.0f}k"
        return str(value)

    def _emit_village_state(self, state, mode_label):
        if state is None:
            return None
        flags = []
        if state.gold_full:
            flags.append('gold ~full')
        if state.elixir_full:
            flags.append('elixir ~full')
        triplet = getattr(self, '_last_hud_triplet', None)
        if triplet is not None:
            storages = f"{self._fmt_resource(triplet[0])} / {self._fmt_resource(triplet[1])} / {self._fmt_resource(triplet[2])}"
            if flags:
                storages += f" ({', '.join(flags)})"
        else:
            storages = ', '.join(flags) if flags else 'filling'
        self._emit_state(state=mode_label, builders=state.builders, lab=state.lab, storages=storages)

    def _wait_for_upgrade_state(self, deadline):
        while getattr(self, '_upgrade_retry_pending', False):
            self._check_stop()
            if deadline and time.time() >= deadline:
                return False
            self._emit_state(note='waiting for readable upgrade balances/builders')
            if self.stop_event.wait(2):
                return False
            self._home_screen_recovery()
            self._maybe_auto_upgrade(force=True)
        return True

    def _maybe_idle(self, deadline):
        """The "run until maxed" idle gate. When both main storages are full and a
    forced upgrade pass could not spend anything, attacking earns nothing — wait
    in place (game session kept alive via recovery on each wake) until a builder
    frees up or loot is spent, instead of stopping or attacking pointlessly.

    Dark elixir has no full-storage indicator; while gold/elixir still have room
    the normal farm loop is what fills DE. Pet House state is invisible on the
    home screen (no HUD chip, no builder-popup row — verified live), so pets are
    the user's manual job and never block idling; the status line calls out an
    idle lab when its first suggested research cannot be started."""
        if getattr(self, '_auto_upgrade_mode', MODE_OFF) not in LIVE_UPGRADE_MODES:
            return None
        if not self._wait_for_upgrade_state(deadline):
            return None
        frame = self.window.screenshot()
        if frame is None:
            return None
        self._update_config_size(frame)
        state = read_village_state(frame)
        self._emit_village_state(state, 'farming')
        if state is None:
            return None
        state = self._read_state_stable()
        if state is None or not state.storages_full:
            return None
        if (not getattr(self, '_gold_pinned', False) or not getattr(self, '_elixir_pinned', False)):
            logger.info('Idle gate: storages ~full but still filling (gold pinned=%s, elixir pinned=%s) — farming on', getattr(self, '_gold_pinned', False), getattr(self, '_elixir_pinned', False))
            return None
        reserve = getattr(self, '_reserve_builders', 1)
        cb = getattr(self, '_status_callback', None)
        logger.info('Idle gate: nothing startable with storages full (%s) — pausing attacks, rechecking every %ds', state.summary(), _IDLE_RECHECK_SECONDS)
        while True:
            self._check_stop()
            if deadline and time.time() >= deadline:
                break
            msg = f"Idling — {state.summary() if state else 'state unreadable'}; recheck in {(_IDLE_RECHECK_SECONDS // 60)}m"
            if state is not None and state.lab_idle:
                msg += ' — lab idle; first suggested research deferred'
            if cb:
                cb(msg)
            self._emit_village_state(state, 'idling')
            if self.stop_event.wait(_IDLE_RECHECK_SECONDS):
                break
            self._home_screen_recovery()
            self._maybe_clan_assist()
            self._maybe_auto_research(force=True)
            state = self._read_state_stable()
            if state is None:
                continue
            if not state.storages_full:
                if state.builders is None:
                    logger.info('Idle: degraded read (%s) — staying idle', state.summary())
                else:
                    logger.info('Idle over: storages have room again (%s)', state.summary())
                    break
                    free = state.free_builders
                    if free is not None and free > reserve:
                        logger.info('Idle over: %d builder(s) free (%s)', free, state.summary())
                        break
        self._auto_upgrade_last_scan = 0
        self._maybe_auto_upgrade(force=True)
        if not self._wait_for_upgrade_state(deadline):
            return None
        if cb:
            cb(('Resuming — ' + state.summary()))
        self._emit_village_state(state, 'farming')

    def _upgrade_walls_pick_resource_and_okay(self):
        """Settled frame → click an affordable resource slot → Okay. If neither resource can
    pay, return False so the caller dismisses without confirming (never confirm a red cost)."""
        frame, settled = self._wall_batch_state()
        if frame is None:
            return False
        if settled is None:
            logger.info('Wall upgrade: batch popup gone before the confirm — nothing bought this pass')
            _dump_debug_frame(frame, 'wallfail')
            return False
        self._update_config_size(frame)
        pair = self._read_wall_batch_pair(frame)
        for _ in range(2):
            if pair.gold.cost_roi_xywh or pair.elixir.cost_roi_xywh:
                break
            if self.stop_event.wait(0.35):
                return False
            frame = self.window.screenshot()
            if frame is None:
                return False
            self._update_config_size(frame)
            pair = self._read_wall_batch_pair(frame)
        picked = False
        if pair.elixir.redness < 0.2 and pair.elixir.cost_roi_xywh and pair.elixir.center:
            logger.info('Wall upgrade: paying with elixir (redness %.2f)', pair.elixir.redness)
            self.input.click(*pair.elixir.center, pause=0.35, rand=False)
            picked = True
        elif pair.gold.redness < 0.2 and pair.gold.cost_roi_xywh and pair.gold.center:
            logger.info('Wall upgrade: paying with gold (redness %.2f)', pair.gold.redness)
            self.input.click(*pair.gold.center, pause=0.35, rand=False)
            picked = True
        frame = self.window.screenshot()
        if frame is None:
            return False
        self._update_config_size(frame)
        if not picked:
            logger.info('Wall upgrade: no affordable resource slot (gold %.2f, elixir %.2f) — dismissing without confirming', pair.gold.redness, pair.elixir.redness)
            if not pair.gold.cost_roi_xywh and not pair.elixir.cost_roi_xywh:
                try:
                    import time as _time
                    import cv2 as _cv2
                    from app.utils.common import get_user_app_data_dir
                    dbg = (get_user_app_data_dir() / 'debug')
                    dbg.mkdir(parents=True, exist_ok=True)
                    path = (dbg / f"wallfail_{int(_time.time())}.jpg")
                    _cv2.imwrite(str(path), frame, [_cv2.IMWRITE_JPEG_QUALITY, 88])
                    logger.info('Wall upgrade: confirm-time frame saved to %s', path)
                except Exception:
                    logger.debug('Wall upgrade: debug frame dump failed', exc_info=True)
            return False
        fh_c, fw_c = frame.shape[:2]
        confirm_roi = (fw_c // 4, fh_c // 4, fw_c // 2, fh_c // 2)
        ox, oy = self._wait_for_image('okay.png', timeout=2.5, error=False, region=confirm_roi, threshold=0.65)
        if not ox:
            cframe = self.window.screenshot()
            if cframe is not None:
                ox, oy = find_ui_label(cframe, self.vision, ('Okay', 'Confirm'), region=confirm_roi, min_confidence=45)
        if ox:
            self.input.click(ox, oy, pause=0.3, rand=False)
            logger.info('Wall upgrade batch confirmed')
            return True
        return False

    def _read_wall_batch_pair(self, frame):
        """Read Gold/Elixir upgrade slots & cost redness, lowering threshold in laptop wall mode if needed."""
        pair = VisionService.upgrade_cost_redness_by_resource_icons(frame, match_threshold=0.78)
        if not pair.gold.cost_roi_xywh or not pair.elixir.cost_roi_xywh or min(pair.gold.match_confidence, pair.elixir.match_confidence) < 0.72:
            pair = VisionService.upgrade_cost_redness_by_resource_icons(frame, match_threshold=0.62)
        if getattr(self, '_laptop_wall_mode', False) and not (pair.gold.cost_roi_xywh or pair.elixir.cost_roi_xywh):
            fh, fw = frame.shape[:2]
            bar_roi = (0, int(fh * 0.65), int(fw * 0.72), max(1, fh - int(fh * 0.65)))
            pair = VisionService.upgrade_cost_redness_by_resource_icons(frame, match_threshold=0.55, region=bar_roi)
        return pair

    def _laptop_wall_grid_rois(self, frame, pair):
        """ROIs for the 2-row 3x2 laptop wall batch layout: [-1][+10][+1] above [Gold][Elixir][Ring]."""
        fh, fw = frame.shape[:2]
        gx = gy = ex = ey = None
        if pair is not None:
            if pair.gold.center:
                gx, gy = int(pair.gold.center[0]), int(pair.gold.center[1])
            if pair.elixir.center:
                ex, ey = int(pair.elixir.center[0]), int(pair.elixir.center[1])
        if gx is not None and ex is not None:
            col_step = max(int(fw * 0.055), abs(ex - gx))
            row_y = (gy + ey) // 2
        elif ex is not None:
            col_step = max(24, int(fw * 0.078))
            gx, row_y = ex - col_step, ey
        elif gx is not None:
            col_step = max(24, int(fw * 0.078))
            ex, row_y = gx + col_step, gy
        else:
            fallback = (int(fw * 0.15), int(fh * 0.66), int(fw * 0.45), int(fh * 0.14))
            return (fallback, fallback)
        top_y0 = max(0, row_y - int(fh * 0.168))
        top_h = min(max(1, fh - top_y0), max(24, int(fh * 0.115)))
        add_x0 = max(0, min(fw - 1, ex + int(col_step * 0.50)))
        add_w = min(max(1, fw - add_x0), max(24, int(col_step * 0.95)))
        rem_x0 = max(0, gx - int(col_step * 0.50))
        rem_w = min(max(1, fw - rem_x0), max(24, col_step))
        return ((add_x0, top_y0, add_w, top_h), (rem_x0, top_y0, rem_w, top_h))

    def _wall_batch_state(self, polls=_WALL_POPUP_SETTLE_POLLS):
        """Fresh frame plus its cost-button reading, once the batch popup is readable.

    Returns ``(frame, pair)``, or ``(frame, None)`` when the popup stayed unreadable.

    One frame is not evidence. The popup animates for around a second after every add
    or remove, and its cost icons do not match while it does — so treating the first
    unreadable frame as "the popup is closed" ended batches one frame after a
    successful add and threw the whole batch away unconfirmed (live repro: "cost
    buttons not visible — popup not open" immediately after "1 wall(s) added").
    """
        frame = None
        for _ in range(max(1, int(polls))):
            self._check_stop()
            frame = self.window.screenshot()
            if frame is not None:
                self._update_config_size(frame)
                pair = self._read_wall_batch_pair(frame)
                if pair.gold.cost_roi_xywh or pair.elixir.cost_roi_xywh:
                    return (frame, pair)
            if not self.stop_event.wait(0.25):
                continue
            return (frame, None)
        return (frame, None)

    def _wall_button_strip_roi(self, frame, pair):
        """ROI over the batch popup's button row — Remove Wall, Add Wall, the two costs.

    Anchored on the cost text, because that is the one part of the popup that is read
    reliably. The add/remove art is a nine-pixel-wide sliver at the authoring
    resolution, so on a small window it matches dozens of places at 0.75+ — including
    the "Wall (Level 14) x 1" title one row above the buttons. The rightmost /
    leftmost tie-break inside those finders then picks exactly that false hit: live at
    1299x731 both Add Wall and Remove Wall resolved to (620, 519), 63 px above the
    real buttons, so the add clicks sailed over the top of the popup while the batch
    counted them as added. Nothing above the cost text is a button.
    """
        if getattr(self, '_laptop_wall_mode', False):
            add_roi, _rem_roi = self._laptop_wall_grid_rois(frame, pair)
            return add_roi
        fh, fw = frame.shape[:2]
        top = fh // 2
        rois = []
        gold_cx = None
        if pair is not None:
            rois = [r for r in (pair.gold.cost_roi_xywh, pair.elixir.cost_roi_xywh) if r]
            if pair.gold.center:
                gold_cx = int(pair.gold.center[0])
        if rois:
            top = max(top, min((int(r[1]) for r in rois)))
        strip_h = min(max(1, fh - top), max(24, int(fh * 0.095)))
        if gold_cx is not None:
            x0 = max(0, gold_cx - int(fw * 0.165))
            w = min(fw - x0, max(1, gold_cx - x0))
            return (x0, top, w, strip_h)
        return ((fw // 4), top, (fw // 2), strip_h)

    def _wall_remove_button_rois(self, frame, pair, fallback_roi=None):
        """Tight ``(template_roi, text_roi)`` candidates for '-1 Remove Wall'.

        Walls with >=10 available show a 5-button bar ([-1] [+10] [+1] [Gold] [Elixir]),
        putting '-1 Remove Wall' at ~0.209*fw left of Gold instead of ~0.135*fw.
        Vertical slicing around gold_cy excludes village background objects above/below.
        """
        if getattr(self, '_laptop_wall_mode', False):
            _add_roi, rem_roi = self._laptop_wall_grid_rois(frame, pair)
            return [(rem_roi, rem_roi)]
        fh, fw = frame.shape[:2]
        strip = self._wall_button_strip_roi(frame, pair)
        _, top, _, strip_h = strip
        if pair is not None and pair.gold.center:
            gold_cx, gold_cy = int(pair.gold.center[0]), int(pair.gold.center[1])
            y0 = max(0, gold_cy - int(fh * 0.016))
            sh = min(max(1, fh - y0), max(18, int(fh * 0.042)))
            slots = []
            for left_frac in (0.232, 0.160):
                rx0 = max(0, gold_cx - int(fw * left_frac))
                rw = min(max(1, fw - rx0), max(20, int(fw * 0.045)))
                tx0 = max(0, rx0 - int(fw * 0.010))
                tw = min(max(1, fw - tx0), max(24, int(fw * 0.065)))
                slots.append(((rx0, y0, rw, sh), (tx0, top, tw, strip_h)))
            return slots
        fb = fallback_roi or strip
        return [(fb, fb)]

    def _wall_cost_signature(self, frame, pair):
        """The batch price as pixels. It changes with every wall added or removed, so it
    is how a click that landed is told from one the popup swallowed.

    Widened around the cost ROI on purpose: that ROI is a 41x9 slice of the middle of
    the number, and a batch going from 2,000,000 to 4,000,000 changes only the leading
    digit, which falls outside it — three adds in a row read as "nothing happened"
    while the popup counted happily up to x4. Three ROI widths across covers the whole
    price, and two settled frames of an untouched popup differ by exactly 0.00, so
    there is no noise to leave headroom for.
    """
        if frame is None or pair is None:
            return None
        fh, fw = frame.shape[:2]
        parts = []
        for slot in (pair.gold, pair.elixir):
            roi = getattr(slot, 'cost_roi_xywh', None)
            if not roi:
                continue
            x, y, w, h = (int(roi[0]), int(roi[1]), max(1, int(roi[2])), max(1, int(roi[3])))
            crop = frame[max(0, (y - h)):min(fh, (y + (2 * h))), max(0, (x - w)):min(fw, (x + (2 * w)))]
            if not crop.size:
                continue
            parts.append(cv2.resize(crop, (72, 24)).astype(np.int16))
        return parts or None

    @staticmethod
    def _wall_cost_changed(before, after):
        """True when the two price readings differ (or either could not be taken — an
    unreadable price is not evidence that the click was lost)."""
        if (not before or not after or len(before) != len(after)):
            return True
        return any((float(np.mean(np.abs((a - b)))) >= _WALL_COST_CHANGE_DIFF for b, a in zip(before, after)))

    def _wait_for_wall_batch_popup(self, polls=_WALL_POPUP_SETTLE_POLLS):
        """True once the batch popup is up, judged by its Add Wall button."""
        frame = None
        for _ in range(max(1, int(polls))):
            self._check_stop()
            frame, pair = self._wall_batch_state(polls=1)
            if frame is not None and pair is not None:
                strip = self._wall_button_strip_roi(frame, pair)
                if (VisionService.find_active_addwall(frame, region=strip, template_threshold=0.75)[0]
                        or VisionService.find_active_addwall(frame, region=strip, template_threshold=0.60)[0]
                        or find_ui_label(frame, self.vision, 'Add Wall', region=strip, min_confidence=50)[0]):
                    return True
            if not self.stop_event.wait(0.3):
                continue
            return False
        _dump_debug_frame(frame if frame is not None else None, 'wallbatch')
        return False

    def _add_one_wall(self, frame, pair, strip_roi):
        """Put one wall into the batch, verified. Returns ``(frame, pair, added)``.

    Verified for the same reason removing is: the popup animates for about a second
    after each add and a click sent into that window is dropped silently. Counting the
    clicks instead of the walls is what let a pass report "3 wall(s) added to batch"
    and buy one.
    """
        for attempt in range(_WALL_ADD_ATTEMPTS):
            awx, awy = VisionService.find_active_addwall(frame, region=strip_roi, template_threshold=0.75)
            if not awx:
                awx, awy = VisionService.find_active_addwall(frame, region=strip_roi, template_threshold=0.60)
            if not awx and getattr(self, '_laptop_wall_mode', False) and strip_roi:
                sx, sy, sw, sh = strip_roi
                ax, ay = find_ui_label(frame, self.vision, 'Add Wall', region=strip_roi, min_confidence=50)
                if ax is not None:
                    fh_a, fw_a = frame.shape[:2]
                    upper = frame[max(0, sy):min(fh_a, sy + max(1, int(sh * 0.65))), max(0, sx):min(fw_a, sx + sw)]
                    if upper.size and VisionService.lime_fraction(upper) >= 0.12:
                        awx, awy = (sx + sw // 2, sy + sh // 2)
            if not awx:
                return (frame, pair, False)
            before = self._wall_cost_signature(frame, pair)
            self.input.click(awx, awy, pause=_WALL_ADD_CLICK_PAUSE, rand=False)
            new_frame, new_pair = self._wall_batch_state()
            if new_pair is None:
                return (frame, pair, False)
            after = self._wall_cost_signature(new_frame, new_pair)
            frame, pair = new_frame, new_pair
            if self._wall_cost_changed(before, after):
                return (frame, pair, True)
            logger.info('Wall upgrade: add click %d/%d left the batch unchanged — retrying', (attempt + 1), _WALL_ADD_ATTEMPTS)
            _dump_debug_frame(frame, 'walladd')
        return (frame, pair, False)

    def _remove_one_wall(self, frame, pair, mid_roi, why):
        """Take one wall back out of the batch, verified. Returns the new (frame, pair).

    Verified because a single click is not reliable here: one sent while the popup is
    still animating is swallowed silently (live repro: the count stayed at x2 and the
    batch was discarded, then the same click at the same spot worked a second later).
    """
        logger.info('Wall upgrade: removing one wall — %s', why)
        for attempt in range(_WALL_REMOVE_ATTEMPTS):
            rwx, rwy = (None, None)
            slots = self._wall_remove_button_rois(frame, pair, fallback_roi=mid_roi)
            for tpl_roi, _text_roi in slots:
                rwx, rwy = VisionService.find_active_removewall(frame, region=tpl_roi, template_threshold=0.72, yellow_threshold=0.50)
                if rwx:
                    break
            if not rwx:
                fh_r, fw_r = frame.shape[:2]
                for tpl_roi, text_roi in slots:
                    ox, oy = find_ui_label(frame, self.vision, ('Remove Wall', 'Remove'), region=text_roi, min_confidence=45)
                    if not ox:
                        continue
                    rx0, ry0, rw, rh = tpl_roi
                    if VisionService.yellow_fraction(frame[ry0:min(fh_r, ry0 + rh), rx0:min(fw_r, rx0 + rw)]) >= 0.35:
                        rwx, rwy = ox, oy
                        break
            if not rwx:
                if attempt > 0 and not self.stop_event.wait(0.45):
                    settled_frame, settled_pair = self._wall_batch_state(polls=2)
                    if settled_pair is not None:
                        return (settled_frame, settled_pair)
                logger.info('Wall upgrade: no Remove Wall button to click')
                return (frame, pair)
            self.input.click(rwx, rwy, pause=0.55, rand=False)
            new_frame, new_pair = self._wall_batch_state()
            if new_pair is None:
                return (frame, pair)
            frame, pair = new_frame, new_pair
            if pair.gold.redness < 0.2 or pair.elixir.redness < 0.2:
                return (frame, pair)
            if not self.stop_event.wait(0.3):
                settled_frame, settled_pair = self._wall_batch_state(polls=2)
                if settled_pair is not None:
                    frame, pair = settled_frame, settled_pair
                    if pair.gold.redness < 0.2 or pair.elixir.redness < 0.2:
                        return (frame, pair)
            logger.info('Wall upgrade: batch still unaffordable after remove %d/%d', (attempt + 1), _WALL_REMOVE_ATTEMPTS)
        return (frame, pair)

    def _find_upgrade_more_button(self, frame):
        """Locate the wall bar's 'Upgrade More' button via template or stacked OCR ('Upgrade' over 'More')."""
        if frame is None or getattr(frame, 'size', 0) == 0:
            return (None, None)
        bot_roi = VisionService.bottom_half_region(frame)
        pt = self.vision.find_template(frame, 'upgrademore.png', threshold=0.75, region=bot_roi)
        if pt[0] is not None:
            return pt
        fh, fw = frame.shape[:2]
        laptop = getattr(self, '_laptop_wall_mode', False)
        bar_roi = (int(fw * 0.15), int(fh * (0.68 if laptop else 0.72)), int(fw * 0.58), int(fh * (0.25 if laptop else 0.20)))
        upscale = 3 if fw <= 1400 else 2
        clean = lambda s: ''.join(ch for ch in str(s).lower() if ch.isalpha())
        floors = (210, 185) if laptop else (210,)
        for floor in floors:
            words = (self.vision.find_words_ocr(frame, region=bar_roi, white_text=True, brightness_floor=floor, roi_upscale=upscale, tesseract_config='--psm 11') or [])
            more_words = [w for w in words if clean(w.text) == 'more' and float(getattr(w, 'confidence', 0) or 0) >= 60]
            upg_words = [w for w in words if 'upgrade' in clean(w.text) and float(getattr(w, 'confidence', 0) or 0) >= 50]
            for mw in more_words:
                mcx = mw.left + (mw.width // 2)
                for uw in upg_words:
                    ucx = uw.left + (uw.width // 2)
                    dy = mw.top - uw.top
                    if 0 < dy <= max(20, int(fh * 0.06)) and abs(mcx - ucx) <= max(30, int(fw * 0.04)):
                        return (mcx, (uw.top + mw.top + mw.height) // 2)
            confident_more = [w for w in more_words if float(getattr(w, 'confidence', 0) or 0) >= 75]
            if len(confident_more) == 1:
                mw = confident_more[0]
                return (mw.left + (mw.width // 2), max(0, mw.top - int(fh * 0.01)))
        return (None, None)

    def _upgrade_single_wall_from_bar(self, frame):
        """Fallback on an open Wall bar: click an affordable (non-red) Elixir/Gold 'Upgrade' button and confirm."""
        if frame is None or getattr(frame, 'size', 0) == 0:
            return False
        fh, fw = frame.shape[:2]
        bar_roi = (int(fw * 0.15), int(fh * 0.68), int(fw * 0.58), int(fh * 0.24))
        upscale = 3 if fw <= 1400 else 2
        left_floor = int(fw * 0.20) if getattr(self, '_laptop_wall_mode', False) else int(fw * 0.35)
        clean = lambda s: ''.join(ch for ch in str(s).lower() if ch.isalpha())
        candidates = []
        for floor in (210, 185):
            words = (self.vision.find_words_ocr(frame, region=bar_roi, white_text=True, brightness_floor=floor, roi_upscale=upscale, tesseract_config='--psm 11') or [])
            more_words = [w for w in words if clean(w.text) == 'more']
            upg_words = [w for w in words if clean(w.text) == 'upgrade' and float(getattr(w, 'confidence', 0) or 0) >= 65 and w.left >= left_floor]
            for uw in upg_words:
                ucx = uw.left + (uw.width // 2)
                if any(0 < (mw.top - uw.top) <= int(fh * 0.06) and abs((mw.left + mw.width // 2) - ucx) <= int(fw * 0.04) for mw in more_words):
                    continue
                y0 = max(0, uw.top - int(fh * 0.082))
                y1 = max(y0 + 1, uw.top - int(fh * 0.052))
                x0 = max(0, uw.left - int(fw * 0.015))
                x1 = min(fw, uw.left + uw.width + int(fw * 0.030))
                patch = frame[y0:y1, x0:x1]
                if patch.size == 0:
                    continue
                red = VisionService.red_hue_fraction(patch, sat_floor=90, val_floor=120)
                if red >= 0.05:
                    continue
                pink = VisionService.pink_fraction(patch)
                yellow = VisionService.yellow_fraction(patch)
                if pink >= 0.025 and pink >= yellow:
                    candidates.append((0, (ucx, uw.top - int(fh * 0.02)), 'elixir'))
                elif yellow >= 0.025:
                    candidates.append((1, (ucx, uw.top - int(fh * 0.02)), 'gold'))
            if candidates:
                break
        if not candidates:
            return False
        candidates.sort(key=lambda item: item[0])
        _, click_pt, kind = candidates[0]
        logger.info('Wall upgrade: clicking single-wall %s Upgrade button at %s', kind, click_pt)
        self.input.click(*click_pt, pause=0.35, rand=False)
        confirm_roi = (int(fw * 0.35), int(fh * 0.45), int(fw * 0.50), int(fh * 0.45))
        stop_ev = getattr(self, 'stop_event', None)
        for attempt in range(4):
            if attempt:
                if stop_ev is not None:
                    if stop_ev.wait(0.25):
                        return True
                else:
                    time.sleep(0.25)
            confirm = self.window.screenshot()
            if confirm is None:
                continue
            ox, oy = self.vision.find_template(confirm, 'okay.png', threshold=0.65, region=confirm_roi)
            if not ox:
                ox, oy = find_ui_label(confirm, self.vision, ('Confirm', 'Okay'), region=confirm_roi, min_confidence=45)
            if ox:
                self.input.click(ox, oy, pause=0.25, rand=False)
                logger.info('Wall upgrade: confirmed single-wall upgrade at (%d, %d)', ox, oy)
                break
        return True

    def _upgrade_walls_after_wall_click(self):
        """Process wall selection after clicking a Wall row; return True when an upgrade was confirmed."""
        umx, umy = (None, None)
        bar_frame = None
        for _attempt in range(6):
            self._check_stop()
            bar_frame = self.window.screenshot()
            if bar_frame is None:
                return False
            self._update_config_size(bar_frame)
            umx, umy = self._find_upgrade_more_button(bar_frame)
            if umx:
                break
            if not self.stop_event.wait(0.3):
                continue
            return False
        if not umx:
            if bar_frame is not None and self._upgrade_single_wall_from_bar(bar_frame):
                return True
            logger.info('Wall upgrade: Upgrade More not visible after Wall row click — dismissing and skipping this pass')
            if bar_frame is not None:
                _dump_debug_frame(bar_frame, 'wallrow')
                self._dismiss_okay_or_exit_on_frame(bar_frame)
            return False
        self.input.click(umx, umy, pause=0.4, rand=False)
        if not self._wait_for_wall_batch_popup(polls=5):
            cur = self.window.screenshot()
            if cur is not None and self._upgrade_single_wall_from_bar(cur):
                return True
            logger.info('Wall upgrade: the batch popup never opened after Upgrade More — dismissing')
            return False
        if self.stop_event.wait(_WALL_POPUP_ANIMATION_SECONDS):
            return False
        added = 0
        for _ in range(_WALL_BATCH_MAX_ADDS):
            self._check_stop()
            frame, pair = self._wall_batch_state()
            if pair is None:
                logger.info('Wall upgrade: batch popup unreadable after %d polls — stopping batch', _WALL_POPUP_SETTLE_POLLS)
                _dump_debug_frame(frame, 'wallbatch')
                break
            if pair.gold.redness >= 0.2 and pair.elixir.redness >= 0.2:
                break
            strip_roi = self._wall_button_strip_roi(frame, pair)
            frame, pair, ok = self._add_one_wall(frame, pair, strip_roi)
            if not ok:
                break
            added += 1
        self._check_stop()
        frame, pair = self._wall_batch_state()
        if pair is None:
            logger.info('Wall upgrade: batch popup unreadable before confirming — dismissing')
            _dump_debug_frame(frame, 'wallbatch')
            return False
        mid_roi = self._wall_button_strip_roi(frame, pair)
        if added and pair.gold.redness >= 0.2 and pair.elixir.redness >= 0.2:
            frame, pair = self._remove_one_wall(frame, pair, mid_roi, 'unaffordable on both resources')
        elif added > 1 and pair.elixir.redness >= 0.2 and pair.gold.redness < 0.2 and pair.gold.cost_roi_xywh:
            frame, pair = self._remove_one_wall(frame, pair, mid_roi, 'gold is the payer — keeping the attack entry fee')
        logger.info('Wall upgrade: %d wall(s) added to batch', added)
        return bool(self._upgrade_walls_pick_resource_and_okay())

    def _upgrade_walls(self):
        """Open builder menu, scroll to Wall, upgrade batch or single wall, deselect, and zoom out."""
        if getattr(self, '_advisor', None) is None:
            self._advisor = UpgradeAdvisor(self.window, self.input, self.vision, self.config, self.stop_event)
        if not self._advisor._open_builder_popup():
            logger.info('Wall upgrade: builder list / Buildings & Heroes panel unavailable — skipping this pass')
            if not self.stop_event.is_set():
                self._deselect_wall_ui()
            return False
        if self.stop_event.wait(_WALL_MENU_OPEN_SECONDS):
            return False
        wall_pt = None
        candidate = None
        scrolls = 0
        signature = None
        stalls = 0
        for _ in range((_WALL_MENU_SCROLL_STEPS * 2)):
            self._check_stop()
            frame, found = self._find_wall_row_once()
            if found:
                if scrolls == 0 or (candidate and abs((found[1] - candidate[1])) <= self.config.scale_scalar(_WALL_ROW_STABLE_TOL)):
                    wall_pt = found
                    if scrolls:
                        logger.info('Wall upgrade: Wall row found after %d scroll nudge(s)', scrolls)
                    break
                candidate = found
                if self.stop_event.wait(0.15):
                    return False
            else:
                candidate = None
                new_signature = self._wall_menu_signature(frame)
                if signature is not None and new_signature is not None and float(np.mean(np.abs(new_signature - signature))) < _WALL_MENU_BOTTOM_DIFF:
                    stalls += 1
                    if stalls >= 2:
                        logger.info('Wall upgrade: reached the end of the builder list after %d nudge(s) with no Wall row', scrolls)
                        break
                else:
                    stalls = 0
                signature = new_signature
                scrolls += 1
                if scrolls >= _WALL_MENU_SCROLL_STEPS:
                    break
                self.input.scroll(*self._wall_menu_scroll_point(), _WALL_MENU_WHEEL_CLICKS, fast=True)
                if not self.stop_event.wait(0.3):
                    continue
                return False
        if not wall_pt:
            logger.info('Wall upgrade: no Wall row in the builder list — skipping this pass')
            self._deselect_wall_ui()
            return False
        self.input.click(*wall_pt, pause=0.45, rand=False)
        upgraded = self._upgrade_walls_after_wall_click()
        if not self.stop_event.is_set():
            self._deselect_wall_ui(zoom_out=True)
        return upgraded

    def _dismiss_okay_or_exit_on_frame(self, frame):
        """If ``okay.png``, ``exit.png``, or a known dialog-specific control is visible,
    click it. Returns True if dismissed. The Daily Reward popup (blocked the bot a
    whole night) must be CLAIMED before its X works ("Claim reward first!"), so the
    green Claim button outranks its grey X; both have their own art (exit.png does
    not match)."""
        names = ['okay.png', 'exit.png']
        for extra in ('claim_btn.png', 'dailyreward_x.png', 'needgold_x.png'):
            if not get_template_path(extra).exists():
                continue
            names.append(extra)
        for name in names:
            x, y = self.vision.find_template(frame, name)
            if not x:
                continue
            self.input.click(x, y, pause=0.15)
            return True
        return False

    def _wait_for_attack_with_nudge(self, timeout=10, error=True):
        """Poll bottom-half ``attack.png``; dismiss ``okay`` / ``exit`` popups first; else empty + scroll."""
        start = time.time()
        next_capital_scan = 0.0
        while (time.time() - start) < timeout:
            self._check_stop()
            frame = self.window.screenshot()
            if frame is None:
                if self.stop_event.wait(0.5):
                    return (None, None)
            else:
                self._update_config_size(frame)
                if self._dismiss_okay_or_exit_on_frame(frame):
                    if self.stop_event.wait(0.25):
                        return (None, None)
                else:
                    now = time.monotonic()
                    if now >= next_capital_scan:
                        next_capital_scan = now + 1.5
                        chx, chy = self._find_capital_return_home_button(frame)
                        if chx:
                            logger.info('Attack wait: Capital screen detected — clicking Return Home')
                            self.input.click(chx, chy, pause=0.3)
                            if self.stop_event.wait(0.5):
                                return (None, None)
                            continue
                    sx, sy = self.vision.find_template(frame, 'surrender.png', threshold=0.75)
                    if sx:
                        logger.warning('Attack wait: live battle detected (surrender visible) — leaving it to recovery')
                        return (None, None)
                    search_region = self._search_region_for_template(frame, 'attack.png', None, None, 200)
                    ax, ay = self.vision.find_template(frame, 'attack.png', threshold=0.70, region=search_region)
                    if not ax:
                        ax, ay = find_navigation_fallback(frame, self.vision, 'attack.png', region=search_region)
                    if ax:
                        return (ax, ay)
                    self._nudge_view_to_reveal_attack()
                    if self.stop_event.wait(0.35):
                        return (None, None)
                    if (time.time() - start) < timeout:
                        continue
        if error:
            logger.warning('Timeout waiting for attack.png')
        return (None, None)

    def _run_loop(self, method_id, duration_seconds, star_bonus=False, ranked_fill=False, upgrade_walls=False):
        start_time = time.time()
        if self.stop_event.wait(1):
            return None
        frame = self.window.screenshot()
        self._update_config_size(frame)
        empty_pt = self.config.get_point('empty')
        self.input.click(*empty_pt, pause=0.2)
        self.input.scroll(*self._scroll_point(), 20)
        delay = random.uniform(0.1, 0.3)
        if self.stop_event.wait(delay):
            return None
        if star_bonus and self._is_star_bonus_claimed():
            logger.info('Star bonus mode: no star bonus template matched on home — nothing to collect. Finishing without attacks.')
            return None
        deadline = (start_time + duration_seconds) if duration_seconds else None
        self._maybe_clan_assist()
        self._maybe_auto_research()
        self._maybe_upgrade_walls(upgrade_walls)
        self._maybe_auto_upgrade()
        self._maybe_idle(deadline)
        cb = getattr(self, '_status_callback', None)
        troop_failures = 0
        while deadline is None or time.time() < deadline:
            self._check_stop()
            outcome = self._find_match_and_attack(method_id, ranked_fill)
            self._return_home()
            self._home_screen_recovery()
            if outcome == 'ranked_limit':
                return None
            if outcome == 'troop':
                troop_failures += 1
                if troop_failures >= _TROOP_FAILURE_LIMIT:
                    if deadline is None:
                        msg = f"Troops not found {troop_failures} times in a row — backing off {(_IDLE_RECHECK_SECONDS // 60)}m, then retrying (run until maxed)."
                        logger.warning(msg)
                        if cb:
                            cb(msg)
                        troop_failures = 0
                        if self.stop_event.wait(_IDLE_RECHECK_SECONDS):
                            return None
                        self._home_screen_recovery()
                    msg = f"Troops not found {troop_failures} times in a row — stopping. Check the army / saved recipe."
                    logger.warning(msg)
                    if cb:
                        cb(msg)
                    return None
                msg = f"Troops not found ({troop_failures}/{_TROOP_FAILURE_LIMIT}) — retrying in {_TROOP_RETRY_WAIT_SECONDS}s."
                logger.warning(msg)
                if cb:
                    cb(msg)
                self._multi_run_collect_home_village_resources()
                if self.stop_event.wait(_TROOP_RETRY_WAIT_SECONDS):
                    return None
            else:
                troop_failures = 0
            self._maybe_clan_assist()
            self._maybe_auto_research()
            self._maybe_upgrade_walls(upgrade_walls)
            self._maybe_auto_upgrade()
            self._maybe_idle(deadline)
            self.input.scroll(*self._scroll_point(), 5)
            if self.stop_event.wait(random.uniform(0.15, 0.25)):
                return None
            if star_bonus and self._is_star_bonus_claimed():
                logger.info('Star bonus claimed (star icons no longer visible). Stopping.')
                return None
            if deadline is None:
                continue
            if time.time() < deadline:
                continue

    def _run_builder_base_loop(self, duration_seconds, star_bonus=False):
        """Builder Base farming: Attack → Find Now → Baby Dragon deploy → end battle or surrender → Return Home."""
        start_time = time.time()
        cb = getattr(self, '_status_callback', None)
        if self.stop_event.wait(1):
            return None
        frame = self.window.screenshot()
        if frame is not None:
            self._update_config_size(frame)
        empty_pt = self.config.get_point('empty')
        self.input.click(*empty_pt, pause=0.2)
        self.input.scroll(*self._scroll_point(), 20)
        if self.stop_event.wait(random.uniform(0.1, 0.3)):
            return None
        if star_bonus and self._is_bb_star_bonus_finished():
            msg = 'Builder Base star bonus: bstar.png not visible — nothing to collect. Finishing without attacks.'
            logger.info(msg)
            if cb:
                cb(msg)
            return None
        while (time.time() - start_time) < duration_seconds:
            self._check_stop()
            self.input.scroll(*self._scroll_point(), 20)
            if self.stop_event.wait(random.uniform(0.1, 0.25)):
                return None
            ax, ay = self._wait_for_image('attack.png', timeout=10)
            if not ax:
                logger.warning('Builder Base: attack.png not found')
            else:
                self.input.click(ax, ay, pause=0.15)
                fx, fy = self._wait_for_image('findnow.png', timeout=10)
                if not fx:
                    logger.warning('Builder Base: findnow.png not found')
                else:
                    self.input.click(fx, fy, pause=0.15)
                    bx, by = self._wait_for_image('babydragon.png', timeout=30, error=False)
                    if not bx:
                        msg = 'Builder Base: babydragon.png not found after Find Now'
                        logger.warning(msg)
                        if cb:
                            cb(msg)
                    else:
                        frame = self.window.screenshot()
                        if frame is None:
                            continue
            self._update_config_size(frame)
            h, w = frame.shape[:2]
            cy = h // 2
            cx = w // 2
            self.input.move(cx, cy)
            if self.stop_event.wait(0.05):
                return None
            self.input.scroll(cx, cy, 4)
            if self.stop_event.wait(0.15):
                return None
            frame = self.window.screenshot()
            if frame is None:
                continue
            self._update_config_size(frame)
            if not self._deploy_bb_baby_dragons(frame):
                logger.warning('Builder Base: babydragon.png lost after zoom nudge / deploy failed')
            else:
                if self._loot_prioritise == 'elixir':
                    self._bb_surrender_and_return_home()
                elif self._loot_prioritise == 'gold':
                    self._bb_gold_prioritise_end_battle_and_return_home()
                else:
                    self._bb_end_battle_and_return_home()
                self._bb_collect_elixir_cart_after_attack()
                if star_bonus and self._is_bb_star_bonus_finished():
                    logger.info('Builder Base star bonus finished (bstar.png no longer visible). Stopping.')
                    return None
                if self.stop_event.wait(random.uniform(0.35, 0.6)):
                    return None
                if (time.time() - start_time) < duration_seconds:
                    continue

    def _bb_pan_down_left_from_center(self):
        """Pan BB view down-left from screen center (~500px) to reveal the boat / elixir cart."""
        self._check_stop()
        frame = self.window.screenshot()
        if frame is None or frame.size == 0:
            return None
        self._update_config_size(frame)
        h, w = frame.shape[:2]
        cx = ((w // 2) + random.randint(-25, 25))
        cy = ((h // 2) + random.randint(-25, 25))
        cx = max(8, min((w - 8), cx))
        cy = max(8, min((h - 8), cy))
        self.input.move(cx, cy, 0)
        self.input.mouse_up(cx, cy)
        if self.stop_event.wait(0.06):
            self._check_stop()
        step = 500
        x2 = max(8, min((w - 8), (cx - step)))
        y2 = max(8, min((h - 8), (cy + step)))
        self.input.mouse_down(cx, cy)
        self.input.human_move(cx, cy, x2, y2, duration=random.uniform(0.35, 0.55))
        self.input.mouse_up(x2, y2)
        if self.stop_event.wait(0.45):
            self._check_stop()
            return None

    def _find_bb_full_elixir_cart(self, attempts=3):
        """Up to ``attempts`` screenshots; try fullecart templates in order (top-right quadrant)."""
        empty_pt = self.config.get_point('empty')
        for _ in range(attempts):
            self._check_stop()
            frame = self.window.screenshot()
            if frame is not None:
                self._update_config_size(frame)
                roi = VisionService.top_right_quadrant_region(frame)
                for template in _BB_FULL_ELIXIR_CART_TEMPLATES:
                    x, y = self.vision.find_template(frame, template, threshold=0.8, region=roi)
                    if not x:
                        continue
                    return (x, y)
            self.input.click(*empty_pt, pause=0.15)
        return (None, None)

    def _bb_collect_elixir_cart_after_attack(self):
        """After a BB raid: dismiss popups, pan to cart, collect full elixir cart if visible."""
        if self.stop_event.wait(0.35):
            return None
        self.input.click(*self.config.get_point('empty'), pause=0.15)
        if self.stop_event.wait(0.15):
            return None
        self._bb_pan_down_left_from_center()
        cx, cy = self._find_bb_full_elixir_cart(attempts=3)
        if cx:
            self.input.click(cx, cy, pause=0.2)
            coll_x, coll_y = self._wait_for_image(_BB_COLLECT_TEMPLATE, timeout=8, error=False)
            if coll_x:
                self.input.click(coll_x, coll_y, pause=0.2)
            else:
                logger.warning('Builder Base: collect.png not found after elixir cart')
        else:
            logger.debug('Builder Base: fullecart not visible — skipping cart collect')
        self.input.click(*self.config.get_point('empty'), pause=0.15)

    def _deploy_bb_baby_dragons(self, frame):
        """Find all Baby Dragon icons, deploy on diamond edges, wait, then re-click saved icons."""
        strategy = AttackStrategy(self.input, self.vision, self.config, self.stop_event)
        roi = VisionService.bottom_half_region(frame)
        centers = VisionService.find_all_template_centers(frame, 'babydragon.png', region=roi, max_matches=12, suppress_pad_frac=_BB_TEMPLATE_SUPPRESS_PAD)
        if not centers:
            return False
        deploy_count = len(centers)
        self.input.click(centers[0][0], centers[0][1], pause=0.3, rand=False)
        if self.stop_event.wait(0.2):
            return True
        for px, py in strategy._even_diamond_top_perimeter_points(frame, deploy_count, reserve_top_corner_slot=True):
            self._check_stop()
            self.input.click(px, py, pause=_EDRAG_DELAY, rand=False)
        self._deploy_bb_battle_or_flying_machine(strategy)
        if self._loot_prioritise == 'elixir' or self.stop_event.wait(_BB_BABY_DRAGON_RECLICK_WAIT):
            return True
        for x, y in centers:
            self._check_stop()
            self.input.click(x, y, pause=0.15, rand=False)
        return True

    def _deploy_bb_battle_or_flying_machine(self, strategy):
        """One bar lookup: Battle Machine, else Flying Machine; deploy on a random diamond edge."""
        frame = self.window.screenshot()
        if frame is None:
            return None
        self._update_config_size(frame)
        roi = VisionService.bottom_half_region(frame)
        tx, ty = self.vision.find_template(frame, _BB_BATTLE_MACHINE_TEMPLATE, region=roi)
        if not tx:
            tx, ty = self.vision.find_template(frame, _BB_FLYING_MACHINE_TEMPLATE, region=roi)
        if not tx:
            logger.debug('Builder Base: %s / %s not found on troop bar', _BB_BATTLE_MACHINE_TEMPLATE, _BB_FLYING_MACHINE_TEMPLATE)
            return None
        px, py = strategy._random_diamond_perimeter_point(frame)
        self.input.click(tx, ty, pause=0.3, rand=False)
        if self.stop_event.wait(0.2):
            return None
        self.input.click(px, py, pause=_EDRAG_DELAY, rand=False)

    def _bb_end_battle_and_return_home(self):
        """Wait for natural battle end, dismiss Okay, then tap BB Return Home."""
        ex, ey = self._wait_for_image('endbattle.png', timeout=90, error=False)
        if ex:
            self.input.click(ex, ey, pause=0.15)
        else:
            logger.warning('Builder Base: endbattle.png not found')
            return None
        self._bb_dismiss_okay_and_return_home()

    def _bb_gold_prioritise_end_battle_and_return_home(self):
        """Gold prioritise: wait for 2+ battle stars, then End Battle → Okay → Return Home."""
        start = time.time()
        timeout = 90
        end_battle_clicked = False
        while (time.time() - start) < timeout:
            self._check_stop()
            frame = self.window.screenshot()
            if frame is None:
                if self.stop_event.wait(0.5):
                    return None
            else:
                self._update_config_size(frame)
                bot_roi = VisionService.bottom_half_region(frame)
                stars = VisionService.find_all_template_centers(frame, _BB_BATTLE_STAR_TEMPLATE, threshold=0.8, region=bot_roi, max_matches=3, suppress_pad_frac=0.35)
                if len(stars) >= _BB_GOLD_PRIORITISE_MIN_STARS:
                    bot_roi = VisionService.bottom_half_region(frame)
                    ex, ey = self._match_ui_control(frame, 'endbattle.png', region=bot_roi)
                    if ex:
                        logger.info('Builder Base (gold): %d bbstar.png — clicking endbattle', len(stars))
                        self.input.click(ex, ey, pause=0.15)
                        end_battle_clicked = True
                        break
                if self.stop_event.wait(0.5):
                    return None
                if (time.time() - start) < timeout:
                    continue
        if not end_battle_clicked:
            logger.warning('Builder Base (gold): timed out waiting for %d+ %s', _BB_GOLD_PRIORITISE_MIN_STARS, _BB_BATTLE_STAR_TEMPLATE)
            return None
        self._bb_dismiss_okay_and_return_home()

    def _bb_return_home_template_for_screen(self, width, height):
        """Return (template name, scale_template) for Builder Base Return Home."""
        tw, th = _BB_1080P_CAPTURE_SIZE
        tol = _BB_1080P_SIZE_TOLERANCE
        if abs((width - tw)) <= tol and abs((height - th)) <= tol:
            return (_BB_RETURN_HOME_TEMPLATE_1080P, False)
        return (_BB_RETURN_HOME_TEMPLATE, True)

    def _wait_for_bb_return_home(self, timeout=15):
        """Wait for BB Return Home; picks 1080p-native template when capture is ~1920x1080."""
        start = time.time()
        template_name = _BB_RETURN_HOME_TEMPLATE
        while (time.time() - start) < timeout:
            self._check_stop()
            frame = self.window.screenshot()
            if frame is None:
                continue
            self._update_config_size(frame)
            h, w = frame.shape[:2]
            template_name, scale_template = self._bb_return_home_template_for_screen(w, h)
            search_region = self._search_region_for_template(frame, template_name, None, None, 200)
            x, y = self.vision.find_template(frame, template_name, threshold=0.8, region=search_region, scale_template=scale_template)
            if x:
                return (x, y, template_name)
            if self.stop_event.wait(0.5):
                return (None, None, template_name)
        return (None, None, template_name)

    def _bb_dismiss_okay_and_return_home(self, *, retry_battle_template='endbattle.png', max_retries=_BB_RETURN_HOME_END_BATTLE_RETRIES):
        """Dismiss Okay, tap Return Home; retry battle-end + Okay if Return Home stays hidden."""
        return_home_template = _BB_RETURN_HOME_TEMPLATE
        for attempt in range((max_retries + 1)):
            self._check_stop()
            if attempt > 0:
                bx, by = self._wait_for_image(retry_battle_template, timeout=3, error=False)
                if bx:
                    self.input.click(bx, by, pause=0.15)
                else:
                    logger.debug('Builder Base: %s retry %d/%d — control not visible', retry_battle_template, attempt, max_retries)
            okay_timeout = 10 if attempt == 0 else 5
            ox, oy = self._wait_for_image('okay.png', timeout=okay_timeout, error=False)
            if ox:
                self.input.click(ox, oy, pause=0.15)
            rx, ry, return_home_template = self._wait_for_bb_return_home(timeout=15)
            if rx:
                self.input.click(rx, ry, pause=0.2)
                if attempt > 0:
                    logger.info('Builder Base: return home after %d %s retry(ies)', attempt, retry_battle_template)
                return None
            if not attempt < max_retries:
                continue
            logger.info('Builder Base: %s not found — retrying %s + okay (%d/%d)', return_home_template, retry_battle_template, (attempt + 1), max_retries)
        logger.warning('Builder Base: %s not found after %d %s retries', return_home_template, max_retries, retry_battle_template)

    def _bb_surrender_and_return_home(self):
        """Elixir prioritise: surrender right after deploy, then Okay + Return Home."""
        sx, sy = self._wait_for_image('surrender.png', timeout=10, error=False)
        if sx:
            self.input.click(sx, sy, pause=0.15)
        else:
            logger.warning('Builder Base (elixir): surrender.png not found')
            return None
        self._bb_dismiss_okay_and_return_home(retry_battle_template='surrender.png')

    def _find_match_and_attack(self, method_id, ranked_fill=False):
        """One attack cycle. Returns ``'ranked_limit'`` (stop now), ``'troop'`` (troops missing — retry later), or None."""
        battle_template = 'rankedbattle.png' if ranked_fill else 'farmbattle.png'
        fx, fy = self._find_template_once(battle_template)
        if fx:
            logger.info('Attack: battle-selection screen already open — continuing from Find a Match')
        else:
            ax, ay = self._wait_for_attack_with_nudge()
            if not ax:
                return None
            self._refresh_home_resources()
            self.input.click(ax, ay, pause=0.1)
            fx, fy = self._wait_for_image(battle_template)
        if not fx:
            if ranked_fill:
                frame = self.window.screenshot()
                if find_ui_label(frame, self.vision, 'Join Tournament')[0] is not None:
                    msg = 'Ranked Battle requires joining a tournament in the game before farming.'
                    logger.info(msg)
                    cb = getattr(self, '_status_callback', None)
                    if cb:
                        cb(msg)
                    return 'ranked_limit'
            raise RuntimeError('Battle mode button could not be recognized. Open the Battle menu and check the selected mode; the game UI may need calibration.')
        self.input.click(fx, fy, pause=0.1)
        a2x, a2y = None, None
        live_x = None
        start_wait = time.time()
        while (time.time() - start_wait) < 15:
            self._check_stop()
            live_x, _ = self._find_template_once('surrender.png')
            if live_x is None:
                live_x, _ = self._find_template_once('endbattle.png')
            if live_x is not None:
                logger.info('Battlefield already active after Find a Match — skipping army review button')
                break

            cur_frame = self.window.screenshot()
            if cur_frame is not None and cur_frame.size > 0:
                self._update_config_size(cur_frame)
                a2x, a2y = self._match_ui_control(cur_frame, 'attack2.png')
                if a2x is not None:
                    break

            rfx, rfy = self._find_template_once(battle_template)
            if rfx:
                logger.info('%s still on screen — click was eaten (popup?); re-clicking', battle_template)
                self.input.click(rfx, rfy, pause=0.1)

            if self.stop_event.wait(0.5):
                return None

        if live_x is None and a2x is None:
            live_x, _ = self._wait_for_any_image(('surrender.png', 'endbattle.png'), timeout=10, error=False)

        if live_x is None and a2x is None:
            raise RuntimeError('Army review Attack button could not be recognized; no deployment was attempted.')

        if a2x is not None and live_x is None:
            if method_id == 3 and not self._ensure_valkyrie_army_from_recipes():
                msg = 'Valkyrie army not confirmed (slow screen or missing saved recipe) — attacking with current army'
                logger.warning(msg)
                cb = getattr(self, '_status_callback', None)
                if cb:
                    cb(msg)
            self.input.click(a2x, a2y, pause=0.1)
            if ranked_fill:
                rx, ry = self._wait_for_image('rankedattackconfirm.png', timeout=10)
                if not rx:
                    logger.warning('rankedattackconfirm.png not found after attack2.png')
                else:
                    self.input.click(rx, ry, pause=0.1)

        if live_x is None:
            live_x, _ = self._wait_for_any_image(('surrender.png', 'endbattle.png'), timeout=30)
            if live_x is None:
                raise RuntimeError('Battlefield could not be confirmed after Attack; no deployment was attempted.')
        if not ranked_fill:
            self._skip_low_loot_bases()
        frame = self.window.screenshot()
        if frame is None:
            return None
        self._update_config_size(frame)
        h, w = frame.shape[:2]
        cy = h // 2
        cx = w // 2
        self.input.move(cx, cy)
        if self.stop_event.wait(0.05):
            return None
        self.input.scroll(cx, cy, 3)
        frame = self.window.screenshot()
        if frame is None:
            return None
        self._update_config_size(frame)
        strategy = self._get_strategy(method_id)
        strategy.event_handler = self._battle_rewards
        self._begin_raid(ranked=ranked_fill)
        result = strategy.execute(frame, self.stop_event)
        self._wait_for_battle_end(is_sneaky=method_id == 1)
        if result is False:
            return 'troop'

    def _skip_low_loot_bases(self):
        """On the battle-prep screen: press Next while the base holds less than the
        configured minimum loot.
        """
        has_user_filter = (getattr(self, '_min_gold', 0) > 0 or getattr(self, '_min_elixir', 0) > 0 or getattr(self, '_min_dark_elixir', 0) > 0)
        lf = getattr(self, '_loot_filter', None)
        if not has_user_filter and (lf is None or not lf.enabled or getattr(self, '_loot_filter_off', False)):
            return None

        max_skips = getattr(self, '_max_next_skips', lf.max_skips if lf else 50)
        cb = getattr(self, '_status_callback', None)
        skips = 0

        while True:
            self._check_stop()
            frame = self.window.screenshot()
            if frame is None:
                return None
            self._update_config_size(frame)
            if self.stop_event.wait(0.3):
                return None
            frame = self.window.screenshot()
            if frame is None:
                return None

            gold, elixir, de = self.loot_ocr.read_battle_loot(frame)
            if gold == 0 and elixir == 0 and de == 0:
                alt = self._read_base_loot(polls=1)
                if alt:
                    gold, elixir, de = alt

            logger.info(f"Raid loot found: Gold={gold:,}, Elixir={elixir:,}, DE={de:,} (Target: G>={getattr(self, '_min_gold', 0):,}, E>={getattr(self, '_min_elixir', 0):,}, DE>={getattr(self, '_min_dark_elixir', 0):,})")
            if cb:
                cb(f"Loot: G {gold:,} | E {elixir:,} | DE {de:,}")

            if not has_user_filter and lf is not None:
                if meets((gold, elixir, de), lf):
                    break
            else:
                meets_gold = (gold >= self._min_gold) if self._min_gold > 0 else False
                meets_elixir = (elixir >= self._min_elixir) if self._min_elixir > 0 else False
                meets_de = (de >= self._min_dark_elixir) if self._min_dark_elixir > 0 else False
                huge_loot = (gold >= 1500000 or elixir >= 1500000)

                if getattr(self, '_loot_match_condition', 'any') == 'all':
                    meets_loot = (self._min_gold <= 0 or meets_gold) and (self._min_elixir <= 0 or meets_elixir) and (self._min_dark_elixir <= 0 or meets_de)
                else:
                    meets_loot = meets_gold or meets_elixir or meets_de

                if meets_loot or huge_loot:
                    logger.info(f"Target accepted! Gold={gold:,}, Elixir={elixir:,}, DE={de:,}")
                    if cb:
                        cb(f"Target found: G {gold:,} | E {elixir:,}")
                    break

            skips += 1
            if skips >= max_skips:
                logger.warning(f"Reached max Next skips limit ({max_skips}). Attacking current base.")
                if cb:
                    cb(f"Max skips ({skips}) reached -> attacking")
                break

            self._bases_skipped = getattr(self, '_bases_skipped', 0) + 1
            logger.info(f"Loot below threshold. Clicking Next... (Skip #{skips}/{max_skips}, Total: {self._bases_skipped})")
            if cb:
                cb(f"Skipping base ({skips}/{max_skips})...")
            self._emit_state(skipped=self._bases_skipped)

            nx, ny = self.vision.find_template(frame, TEMPLATE_NEXT_BASE)
            if nx:
                self.input.click(nx, ny, pause=0.2)
            else:
                h_f, w_f = frame.shape[:2]
                next_x = int(0.9135 * w_f)
                next_y = int(0.7185 * h_f)
                self.input.click(next_x, next_y, pause=0.2)

            if not self._wait_for_next_base():
                if self.stop_event.wait(2.5):
                    return None

    def _battle_prep_visible(self, frame):
        """True while the battle-prep controls (Surrender / End Battle) are on screen."""
        for name in ('surrender.png', 'endbattle.png'):
            x, _y = self.vision.find_template(frame, name, threshold=0.70)
            if not x:
                continue
            return True
        return False

    def _wait_for_next_base(self):
        """After pressing Next: let the old base clear, then wait for the new one.

    Live repro: the loot read fired ~1s after Next, while the *old* battle-prep
    screen was still up, so it came back unreadable and the bot attacked a base that
    had not finished loading — "Troop sneaky not found!", because the deploy bar had
    not rendered either. Waiting for the controls to disappear first is what makes
    the wait that follows mean "the next base", not "the last one".
    """
        cleared = False
        for _ in range(_NEXT_CLEAR_POLLS):
            self._check_stop()
            frame = self.window.screenshot()
            if frame is not None and getattr(frame, 'size', 0):
                self._update_config_size(frame)
                if not self._battle_prep_visible(frame):
                    cleared = True
                    break
            if not self.stop_event.wait(0.5):
                continue
            return False
        if not cleared:
            return False
        sx, _sy = self._wait_for_any_image(('surrender.png', 'endbattle.png'), timeout=30, error=False)
        if not sx:
            return False
        if self.stop_event.wait(_NEXT_SETTLE_SECONDS):
            return False
        return True

    def _read_base_loot(self, polls=_LOOT_READ_POLLS, samples=_LOOT_READ_SAMPLES):
        """OCR the enemy loot panel and fold several reads into one.

    Retries while the panel has not rendered yet, then keeps reading until it has
    ``samples`` successful reads to combine — a single read of this panel is wrong
    about half the time on a live client (dropped digit: 705,559 read as 70,559),
    and one low read is the difference between skipping a good base and raiding it.
    Returns the combined triplet, or None once the polls are spent.
    """
        reads = []
        for _ in range(max(1, int(polls))):
            frame = self.window.screenshot()
            if frame is not None:
                self._update_config_size(frame)
                loot = read_enemy_loot(frame)
                if loot is not None:
                    reads.append(loot)
                    if len(reads) >= max(1, int(samples)):
                        break
            if not self.stop_event.wait(0.35):
                continue
            break
        return combine_reads(reads)

    def _get_strategy(self, method_id):
        cb = getattr(self, '_status_callback', None)
        eq = getattr(self, '_earthquake_method', EARTHQUAKE_METHOD_CURVE)
        secondary = getattr(self, '_secondary_troop_template', '')
        secondary_count = getattr(self, '_secondary_troop_count', 12)
        if method_id == 1:
            return TroopSpamStrategy(self.input, self.vision, self.config, self.stop_event, 'sneaky', 15, status_callback=cb, earthquake_method=eq, secondary_template=secondary, secondary_count=secondary_count)
        if method_id == 2:
            return TroopSpamStrategy(self.input, self.vision, self.config, self.stop_event, 'superminion', 3.1, status_callback=cb, earthquake_method=eq, secondary_template=secondary, secondary_count=secondary_count)
        if method_id == 3:
            return TroopSpamStrategy(self.input, self.vision, self.config, self.stop_event, 'valkyrie', 5.5, status_callback=cb, earthquake_method=eq, secondary_template=secondary, secondary_count=secondary_count)
        if method_id == 4:
            return EdragStrategy(self.input, self.vision, self.config, self.stop_event, status_callback=cb, earthquake_method=eq, secondary_template=secondary, secondary_count=secondary_count)
        return TroopSpamStrategy(self.input, self.vision, self.config, self.stop_event, 'sneaky', 15, status_callback=cb, earthquake_method=eq, secondary_template=secondary, secondary_count=secondary_count)

    def _wait_for_battle_end(self, is_sneaky):
        if is_sneaky:
            if self.stop_event.wait(3):
                return None
            sx, sy = self._wait_for_image('surrender.png', timeout=2, error=False)
            if sx:
                self.input.click(sx, sy, pause=0.1)
                return None
            bx, by = self._wait_for_image('endbattle.png', timeout=2, error=False)
            if bx:
                self.input.click(bx, by, pause=0.1)
                return None
            return None
        delay = getattr(self, '_battle_end_delay', 0)
        bx, by = self._wait_for_image('endbattle.png', timeout=60, error=False)
        if bx:
            if delay > 0:
                logger.info(f"1 Star / End Battle active. Waiting {delay}s for troops to clean up additional loot...")
                cb = getattr(self, '_status_callback', None)
                if cb:
                    cb(f"1 Star reached - looting for {delay}s...")
                start_delay = time.time()
                while time.time() - start_delay < delay:
                    if self.stop_event.wait(1.0):
                        return None
                    frame = self.window.screenshot()
                    if frame is not None:
                        ox, oy = self.vision.find_template(frame, 'okay.png')
                        if ox or self._find_return_home_or_chest_claim(frame)[0] is not None:
                            logger.info('Battle naturally finished during post-1-star delay.')
                            return None
                frame = self.window.screenshot()
                if frame is not None:
                    if self.vision.find_template(frame, 'okay.png')[0] is not None or self._find_return_home_or_chest_claim(frame)[0] is not None:
                        logger.info('Battle naturally finished right before End Battle click.')
                        return None
                    nbx, nby = self.vision.find_template(frame, 'endbattle.png')
                    if nbx:
                        bx, by = nbx, nby
            self.input.click(bx, by, pause=0.1)
            return None
        sx, sy = self._wait_for_image('surrender.png', timeout=2, error=False)
        if sx:
            self.input.click(sx, sy, pause=0.1)
            return None

    def _find_return_home_or_chest_claim(self, frame, *, allow_ocr=False):
        """Return ``('return' | 'chest', x, y)`` on ``frame``, or ``(None, None, None)``."""
        if frame is None or not getattr(frame, 'size', 0):
            return (None, None, None)
        bot_roi = VisionService.bottom_half_region(frame)
        aspect_key = getattr(getattr(self, 'config', None), 'aspect_key', ASPECT_16_10)
        returnhome_tpls = ('returnhome.png', 'returnhome2.png') if aspect_key == ASPECT_16_10 else ('returnhome.png',)
        for tpl in returnhome_tpls:
            rx, ry = self.vision.find_template(frame, tpl, threshold=0.72, region=bot_roi)
            if rx:
                return ('return', rx, ry)
        cx, cy = self.vision.find_template(frame, 'chestclaim.png', threshold=0.75, region=bot_roi)
        if cx:
            return ('chest', cx, cy)
        if allow_ocr:
            # All returnhome variants share the same 'Return Home' text label.
            rx, ry = find_navigation_fallback(frame, self.vision, 'returnhome.png')
            if rx:
                return ('return', rx, ry)
        return (None, None, None)

    def _return_home(self):
        """Dismiss Okay if shown during transition, then click ``returnhome`` or ``chestclaim``."""
        kind, hx, hy = self._wait_for_return_home_or_chest_claim(timeout=12)
        saw_okay = bool(getattr(self, '_last_return_saw_okay', False))
        if kind == 'return' and hx:
            self.input.click(hx, hy, pause=0.1)
            t_start = time.time()
            while (time.time() - t_start) < 7.0:
                if self.stop_event.wait(0.35):
                    return saw_okay
                t_frame = self.window.screenshot()
                if t_frame is not None and (self._detect_village_type(t_frame) is not None or is_village_hud(t_frame, self.vision)):
                    break
            return saw_okay
        if kind == 'chest' and hx:
            logger.info('Post-battle UI: chestclaim.png (replacing return home); running chest flow')
            self.input.click(hx, hy, pause=0.2)
            if self.stop_event.wait(0.35):
                return saw_okay
            self._tap_empty_until_chest_continue()
        return saw_okay

    def _wait_for_return_home_or_chest_claim(self, timeout=12):
        """
    Poll one frame for ``returnhome.png`` (+ ``returnhome2.png`` on 16:10 only), ``chestclaim.png``,
    or an ``okay.png`` End Battle confirmation dialog. Checking both in one loop avoids waiting
    5 s for ``okay.png`` when the battle already went straight to Return Home.
    """
        self._last_return_saw_okay = False
        start = time.time()
        next_ocr_time = start + 0.6
        last_okay_click = 0.0
        while (time.time() - start) < timeout:
            self._check_stop()
            frame = self.window.screenshot()
            if frame is None:
                if self.stop_event.wait(0.2):
                    return (None, None, None)
                continue
            self._update_config_size(frame)
            if self._battle_rewards.handle(frame):
                continue
            kind, rx, ry = self._find_return_home_or_chest_claim(frame, allow_ocr=False)
            if kind is not None:
                self._record_raid_result(frame)
                return (kind, rx, ry)
            now = time.time()
            if (now - last_okay_click) >= 0.8:
                okay_region = self._search_region_for_template(frame, 'okay.png', None, None, 200)
                ox, oy = self.vision.find_template(frame, 'okay.png', region=okay_region)
                if ox is not None:
                    self._last_return_saw_okay = True
                    self.input.click(ox, oy, pause=0.1)
                    last_okay_click = time.time()
                    next_ocr_time = max(next_ocr_time, last_okay_click + 0.8)
                    if self.stop_event.wait(0.15):
                        return (None, None, None)
                    continue
            if now >= next_ocr_time:
                next_ocr_time = now + 1.5
                kind, rx, ry = self._find_return_home_or_chest_claim(frame, allow_ocr=True)
                if kind is not None:
                    self._record_raid_result(frame)
                    return (kind, rx, ry)
            if self.stop_event.wait(0.2):
                return (None, None, None)
        logger.warning('Timeout waiting for returnhome.png / returnhome2.png (16:10) or chestclaim.png')
        return (None, None, None)

    def _random_point_chest_tap_through(self):
        """Random point near center-right of the capture for chest tap-through (±85 px from anchor)."""
        w, h = self.config.width, self.config.height
        if w <= 1 or h <= 1:
            w, h = self.config.ref_width, self.config.ref_height
        cx = int((w * 0.75))
        cy = h // 2
        j = 85
        return (max(0, min((w - 1), (cx + random.randint((-j), j)))), max(0, min((h - 1), (cy + random.randint((-j), j)))))

    def _tap_empty_until_chest_continue(self):
        """After ``chestclaim`` was clicked: tap center-right (±85px) until ``chestcontinue.png``, then click it (home)."""
        CHEST_TAP_TIMEOUT = 120
        deadline = (time.time() + CHEST_TAP_TIMEOUT)
        while time.time() < deadline:
            self._check_stop()
            nx, ny = self._random_point_chest_tap_through()
            self.input.click_at(nx, ny, rand=False)
            t0 = time.time()
            if self.stop_event.wait(0.15):
                return None
            frame2 = self.window.screenshot()
            if frame2 is not None:
                self._update_config_size(frame2)
                tx, ty = self.vision.find_template(frame2, 'chestcontinue.png')
                if tx:
                    logger.info('Chest reward: chestcontinue.png found; clicking (expect home village)')
                    self.input.click(tx, ty, pause=0.25)
                    return None
            elapsed = (time.time() - t0)
            to_wait = max(0.05, (0.5 - elapsed))
            if self.stop_event.wait(to_wait):
                return None
            if time.time() < deadline:
                continue
        logger.warning(f"chestcontinue.png not seen within {int(CHEST_TAP_TIMEOUT)}s after chest claim; continuing bot loop")

    def _is_star_bonus_claimed(self):
        """True if neither emptystar nor glowstar matches strongly (bonus claimed / not shown)."""
        frame = self.window.screenshot()
        if frame is None:
            return False
        self._update_config_size(frame)
        for template in ('emptystar.png', 'glowstar.png'):
            _, _, confidence = self.vision.find_template_with_confidence(frame, template, threshold=0)
            if confidence >= _STAR_BONUS_THRESHOLD:
                return False
        return True

    def _is_bb_star_bonus_finished(self):
        """True when ``bstar.png`` is not visible in the bottom half (BB star bonus attacks done)."""
        frame = self.window.screenshot()
        if frame is None:
            return False
        self._update_config_size(frame)
        bot_roi = VisionService.bottom_half_region(frame)
        _, _, confidence = self.vision.find_template_with_confidence(frame, _BB_STAR_BONUS_TEMPLATE, threshold=0.0, region=bot_roi)
        return confidence < _STAR_BONUS_THRESHOLD

    def _find_capital_return_home_button(self, frame):
        """Locate Capital's distinct lower-left Return Home button from its text."""
        if frame is None or frame.size == 0:
            return (None, None)
        h, w = frame.shape[:2]
        region = (0, int(h * 0.72), max(1, int(w * 0.19)), max(1, int(h * 0.28)))
        words = self.vision.find_words_ocr(
            frame,
            region=region,
            min_confidence=20,
            preprocess=True,
            white_text=False,
            tesseract_config='--psm 11'
        )
        return_words = [word for word in words if 'return' in word.text.lower()]
        home_words = [word for word in words if 'home' in word.text.lower()]
        best = None
        best_distance = float('inf')
        max_line_gap = max(20, int(h * 0.11))
        max_word_gap = max(30, int(w * 0.12))
        for return_word in return_words:
            for home_word in home_words:
                dx = abs(return_word.center[0] - home_word.center[0])
                dy = abs(return_word.center[1] - home_word.center[1])
                if dx > max_word_gap or dy > max_line_gap:
                    continue
                distance = dx + dy
                if distance < best_distance:
                    best = (return_word, home_word)
                    best_distance = distance
        if best is None:
            return (None, None)
        first, second = best
        x = (first.center[0] + second.center[0]) // 2
        y = (first.center[1] + second.center[1]) // 2
        return (x, y)

    def _home_screen_recovery(self):
        """Ensures we are back at home screen. Escapes popups, stray screens, live battles, and end screens."""
        for _ in range(15):
            self._check_stop()
            frame = self.window.screenshot()
            if frame is None:
                if self.stop_event.wait(0.5):
                    return None
                continue

            self._update_config_size(frame)
            if self._battle_rewards.handle(frame):
                continue

            # First: check if we are ALREADY back at home village (instant check)
            if (self._detect_village_type(frame) is not None or is_village_hud(frame, self.vision)):
                self._reload_first_seen = None
                return None

            # Handle dismissable popups
            if self._dismiss_okay_or_exit_on_frame(frame):
                if self.stop_event.wait(0.3):
                    return None
                continue

            # Check for Return Home (post-battle result screen)
            rx, ry = self.vision.find_template(frame, 'returnhome.png', threshold=0.72)
            if not rx and self.config.aspect_key == ASPECT_16_10:
                rx, ry = self.vision.find_template(frame, 'returnhome2.png', threshold=0.72)
            if not rx:
                rx, ry = find_navigation_fallback(frame, self.vision, 'returnhome.png')
            if rx:
                self._record_raid_result(frame)
                logger.info('Recovery: clicking Return Home')
                self.input.click(rx, ry, pause=0.25)
                # Wait for transition back to home village
                trans_start = time.time()
                while (time.time() - trans_start) < 7.0:
                    if self.stop_event.wait(0.35):
                        return None
                    t_frame = self.window.screenshot()
                    if t_frame is not None and (self._detect_village_type(t_frame) is not None or is_village_hud(t_frame, self.vision)):
                        logger.info('Recovery: Home Village confirmed after Return Home')
                        return None
                continue

            # Check for live battle (surrender)
            sx, sy = self.vision.find_template(frame, 'surrender.png', threshold=0.75)
            if sx:
                logger.info('Recovery: live battle — surrendering to get home')
                self.input.click(sx, sy, pause=0.25)
                if self.stop_event.wait(0.5):
                    return None
                continue

            # Check for Capital screen return home
            chx, chy = self._find_capital_return_home_button(frame)
            if chx:
                logger.info('Recovery: Capital screen detected — clicking Return Home')
                self.input.click(chx, chy, pause=0.3)
                if self.stop_event.wait(0.5):
                    return None
                continue

            # Check for reload dialog
            if get_template_path('reload.png').exists():
                lx, ly = self.vision.find_template(frame, 'reload.png')
                if lx:
                    now = time.monotonic()
                    first = getattr(self, '_reload_first_seen', None)
                    if first is None:
                        self._reload_first_seen = now
                        logger.warning('Recovery: connection-lost dialog detected — waiting %ds before reloading (another device may be using the account)', _RELOAD_GRACE_SECONDS)
                    elif (now - first) >= _RELOAD_GRACE_SECONDS:
                        logger.warning('Recovery: connection-lost dialog persisted — clicking RELOAD')
                        self.input.click(lx, ly, pause=1.0)
                        self._reload_first_seen = None
                        if self.stop_event.wait(10):
                            return None
                    if self.stop_event.wait(2):
                        return None
                    continue

            if self.stop_event.wait(0.5):
                return None

    def _open_account_settings(self, timeout=10):
        """Open legacy Settings or the October Profile → Settings route.

    Every click requires the visible old icon, recognized profile card, or
    Settings tab. A missing/unreadable route fails without selecting a guess.
    """
        deadline = (time.monotonic() + timeout)
        profile_clicked = False
        while time.monotonic() < deadline:
            self._check_stop()
            frame = self.window.screenshot()
            if frame is None:
                if self.stop_event.wait(0.3):
                    self._check_stop()
            else:
                self._update_config_size(frame)
                stx, sty = self.vision.find_template(frame, 'settings.png')
                if not stx:
                    stx, sty = find_settings_button(frame, self.vision)
                if stx is not None:
                    self.input.click(stx, sty, pause=0.25)
                    return True
                if not profile_clicked:
                    px, py = find_profile_button(frame, self.vision)
                    if px is not None:
                        self.input.click(px, py, pause=0.25)
                        profile_clicked = True
                if self.stop_event.wait(0.3):
                    self._check_stop()
                if time.monotonic() < deadline:
                    continue
        logger.info('Multi-run: Profile / Settings route unreadable; account was not changed')
        return False

    def _switch_account_and_load_home(self, username):
        """Open Settings → Change user, OCR-click username, wait for home. Raises on failure."""
        cb = getattr(self, '_status_callback', None)
        msg = f"Multi-run: switching to {username!r}"
        logger.info(msg)
        if cb:
            cb(msg)
        if not self._open_account_settings():
            raise RuntimeError('Multi-run: Settings not found (open Profile → Settings and retry)')
        cux, cuy = self._wait_for_image('changeuser.png')
        if not cux:
            raise RuntimeError('Multi-run: change user button not found')
        self.input.click(cux, cuy, pause=1)
        ucx, ucy = self._wait_for_player_name(username, timeout=25, min_confidence=70, tesseract_config='--psm 11', match_alnum_only=True, fuzzy_min_ratio=0.8, white_text=True)
        if not ucx:
            err = f"Multi-run: could not find username \"{username}\" on screen (OCR)"
            logger.error(err)
            if cb:
                cb(err)
            raise RuntimeError(err)
        self.input.click(ucx, ucy, pause=0.2)
        if self.stop_event.wait(1):
            self._check_stop()
        ax, ay = self._wake_home_and_wait_for_attack(timeout=30)
        if not ax:
            err = f"Multi-run: Home Village not ready after loading {username!r} (builder.png|gbuilder.png / attack.png timeout after login / leaving Builder Base)"
            logger.error(err)
            if cb:
                cb(err)
            raise RuntimeError(err)
        self._finish_unread_raid('account changed before a result could be recorded')
        self._loot_account = username
        self._advisor = None
        self._research_advisor = None
        self._upgrade_retry_pending = False
        self._auto_upgrade_last_scan = 0
        self._inventory_prev = self._last_hud_triplet = None
        self._gold_pinned = self._elixir_pinned = False

    def _wake_home_and_wait_for_attack(self, timeout=30):
        """
    After switching accounts: dismiss idle UI, then poll the **top half** for village type
    (``mbuilder.png`` = Builder Base; ``builder.png`` or ``gbuilder.png`` = Home Village). If Builder Base,
    leave via :meth:`_leave_builder_base_with_nboat`. When Home Village is detected, return
    ``attack.png`` coordinates from the **bottom half** (battle bar) once visible — same
    template as :meth:`_find_match_and_attack` uses to start battles.
    Each iteration dismisses ``okay.png`` / ``exit.png`` if present, then village / attack logic; else nudge.
    """
        frame = self.window.screenshot()
        self._update_config_size(frame)
        empty_pt = self.config.get_point('empty')
        self.input.click(*empty_pt, pause=0.2)
        self.input.scroll(*self._scroll_point(), 20)
        delay = random.uniform(0.1, 0.3)
        if self.stop_event.wait(delay):
            return (None, None)
        start = time.time()
        next_capital_scan = 0.0
        while (time.time() - start) < timeout:
            self._check_stop()
            frame = self.window.screenshot()
            if frame is not None:
                self._update_config_size(frame)
                if self._dismiss_okay_or_exit_on_frame(frame):
                    if self.stop_event.wait(0.25):
                        return (None, None)
                else:
                    now = time.monotonic()
                    if now >= next_capital_scan:
                        next_capital_scan = now + 1.5
                        chx, chy = self._find_capital_return_home_button(frame)
                        if chx:
                            logger.info('Account load: Capital screen detected — clicking Return Home')
                            self.input.click(chx, chy, pause=0.3)
                            if self.stop_event.wait(0.5):
                                return (None, None)
                            continue
                    top_roi = VisionService.top_half_region(frame)
                    mx, my = self._match_ui_control(frame, 'mbuilder.png', region=top_roi)
                    if mx:
                        logger.info('Account loaded in Builder Base (mbuilder.png); leaving to Home Village')
                        cb = getattr(self, '_status_callback', None)
                        if cb:
                            cb('Multi-run: Builder Base on login — leaving (nboat)')
                        self._leave_builder_base_with_nboat(settle_before_drag=False)
                        if self.stop_event.wait(1):
                            return (None, None)
                    else:
                        if self._detect_village_type(frame) == 'home':
                            bot_roi = VisionService.bottom_half_region(frame)
                            ax, ay = self._match_ui_control(frame, 'attack.png', region=bot_roi)
                            if ax:
                                return (ax, ay)
                        self._nudge_view_to_reveal_attack()
                        if self.stop_event.wait(0.35):
                            return (None, None)
                        if (time.time() - start) < timeout:
                            continue
        return (None, None)

    def _detect_village_type(self, frame=None):
        """Identify the village from builder portraits or primary navigation buttons."""
        if frame is None:
            frame = self.window.screenshot()
        if frame is None or getattr(frame, 'size', 0) == 0:
            return None
        self._update_config_size(frame)
        top_roi = VisionService.top_half_region(frame)
        mx, my = self.vision.find_template(frame, 'mbuilder.png', threshold=0.70, region=top_roi)
        if mx:
            return 'builder'
        hx, hy = self._find_home_village_builder(frame, top_roi)
        if hx:
            return 'home'
        for template in _HOME_VILLAGE_BUILDER_TEMPLATES:
            pt = self.vision.find_template(frame, template, threshold=0.68, region=top_roi)
            if pt[0] is not None:
                return 'home'
        # Fast fallback: check primary village buttons (attack.png or build.png)
        ax, _ = self.vision.find_template(frame, 'attack.png', threshold=0.68)
        if ax is not None:
            return 'home'
        bx, _ = self.vision.find_template(frame, 'build.png', threshold=0.68)
        if bx is not None:
            return 'home'
        return None

    def _go_to_builder_base_with_boat(self):
        """Home Village → Builder Base via ``boat.png``."""
        self._check_stop()
        bx, by = self._wait_for_image('boat.png', timeout=15, error=False)
        if not bx:
            logger.warning('boat.png not found — cannot switch to Builder Base')
            return False
        self.input.click(bx, by, pause=0.25)
        if self.stop_event.wait(1):
            return False
        mx, my = self._wait_for_image('mbuilder.png', timeout=15, error=False)
        if not mx:
            logger.warning('mbuilder.png not found after boat — may still be in Home Village')
            return False
        return True

    def _ensure_correct_village(self, builder_base):
        """Before farming: switch villages if the wrong builder portrait is showing."""
        self._check_stop()
        frame = self.window.screenshot()
        if frame is not None:
            self._update_config_size(frame)
            if self._dismiss_okay_or_exit_on_frame(frame):
                self._home_screen_recovery()
                frame = self.window.screenshot()
                if frame is not None:
                    self._update_config_size(frame)
            chx, chy = self._find_capital_return_home_button(frame)
            if chx:
                logger.info('Startup: Capital screen detected — returning to Home Village')
                self.input.click(chx, chy, pause=0.3)
                self._home_screen_recovery()
        self.input.click(*self.config.get_point('empty'), pause=0.15)
        if self.stop_event.wait(0.2):
            return None
        village = self._detect_village_type()
        if builder_base:
            if village == 'builder':
                return None
            if village == 'home':
                logger.info('Startup: in Home Village but Builder Base was selected — taking boat')
                self._go_to_builder_base_with_boat()
                return None
            logger.warning('Startup: could not detect village (expected Builder Base)')
            return None
        if village == 'home':
            return None
        if village == 'builder':
            logger.info('Startup: in Builder Base but Home Village was selected — leaving (nboat)')
            self._leave_builder_base_with_nboat()
            return None
        logger.warning('Startup: could not detect village (expected Home Village)')

    def _leave_builder_base_with_nboat(self, settle_before_drag=True):
        """
    Pan down-left from screen center (~500px), then click ``nboat.png`` to return to Home Village.
    Does not check ``mbuilder.png`` first — call only when a BB→HV trip is intended.

    ``settle_before_drag``: small delay after prior UI (e.g. collect clicks) before capturing
    dimensions and dragging.
    """
        self._check_stop()
        if settle_before_drag and self.stop_event.wait(0.75):
            self._check_stop()
        logger.info('Leaving Builder Base (drag + nboat)')
        cb = getattr(self, '_status_callback', None)
        if cb:
            cb('Multi-run: leaving Builder Base (nboat)')
        self._bb_pan_down_left_from_center()
        nx, ny = self._wait_for_image('nboat.png', timeout=12, error=False)
        if nx:
            self.input.click(nx, ny, pause=0.25)
            return None
        logger.warning('nboat.png not found after Builder Base drag — may still be in Builder Base')

    def _multi_run_collect_home_village_resources(self):
        """Multi-run: tap Home Village collect bubbles if visible, before taking the boat to Builder Base."""
        cb = getattr(self, '_status_callback', None)
        logger.info('Multi-run: Home Village collect (hgold, helixir, hdelixir)')
        if cb:
            cb('Multi-run: Home Village collect')
        for tpl in ('hgold.png', 'helixir.png', 'hdelixir.png'):
            self._check_stop()
            rx, ry = self._find_template_once(tpl, threshold=0.7)
            if not rx:
                continue
            self.input.click(rx, ry, pause=0.15)

    def _multi_run_builder_base_after_session(self):
        """
    Multi-run only: after an account's farming session, collect Home Village resources if icons
    appear, open the secondary base via boat, collect builder resources if icons appear,
    optionally run the clock boost chain, then leave Builder Base.
    """
        self._multi_run_collect_home_village_resources()
        cb = getattr(self, '_status_callback', None)
        msg = 'Multi-run: Builder Base (boat → collect)'
        logger.info(msg)
        if cb:
            cb(msg)
        bx, by = self._wait_for_image('boat.png', timeout=15, error=False)
        if not bx:
            logger.warning('Multi-run: boat.png not found — skipping Builder Base step')
            return None
        self.input.click(bx, by, pause=0.2)
        if self.stop_event.wait(1):
            self._check_stop()
        for tpl in ('bgold.png', 'belixir.png', 'bgem.png'):
            self._check_stop()
            rx, ry = self._find_template_once(tpl, threshold=0.7)
            if not rx:
                continue
            self.input.click(rx, ry, pause=0.15)
        self._check_stop()
        cx, cy = self._wait_for_image('bclock.png', timeout=2, error=False)
        if cx:
            self.input.click(cx, cy, pause=0.2)
            if self.stop_event.wait(1):
                self._check_stop()
            cbx, cby = self._wait_for_image('clockboost.png', timeout=10, error=False)
            if cbx:
                self.input.click(cbx, cby, pause=0.2)
            if self.stop_event.wait(1):
                self._check_stop()
            bux, buy = self._wait_for_image('boost.png', timeout=10, error=False)
            if bux:
                self.input.click(bux, buy, pause=0.15)
        self._leave_builder_base_with_nboat(settle_before_drag=True)

    def _frame_shows_supercell_login_prompt(self, frame):
        """True if OCR sees the Supercell ID login line (list scroll won't help)."""
        if frame is None or frame.size == 0:
            return False
        words = self.vision.find_words_ocr(frame, query=None, min_confidence=20, preprocess=True, tesseract_config='--psm 11', white_text=True)
        blob = ' '.join([w.text for w in words]).lower()
        if 'supercell id' in blob:
            return True
        if 'log in' in blob and 'supercell' in blob:
            return True
        return False

    def _scroll_player_list_with_drag(self, frame):
        """Drag ~200px upward from lower-right (client coords) to scroll the change-user list."""
        if frame is None or frame.size == 0:
            return None
        h, w = frame.shape[:2]
        x1 = (int((w * 0.86)) + random.randint(-15, 15))
        x1 = max(int((w * 0.72)), min((w - 8), x1))
        y1 = (int((h * 0.86)) + random.randint(-12, 12))
        y1 = max(int((h * 0.55)), min((h - 12), y1))
        y2 = max(int((h * 0.12)), (y1 - 200))
        x2 = x1
        self.input.mouse_down(x1, y1)
        self.input.human_move(x1, y1, x2, y2, duration=random.uniform(0.28, 0.42))
        self.input.mouse_up(x2, y2)

    def _wait_for_player_name(self, text, timeout=25, error=True, region=None, **ocr_kwargs):
        """
    Like :meth:`_wait_for_text`, but after each failed OCR pass drags upward in the lower-right
    to scroll the account list before trying again.

    OCR is limited to the right half of the window unless ``region`` is passed explicitly.
    """
        start = time.time()
        while (time.time() - start) < timeout:
            self._check_stop()
            frame = self.window.screenshot()
            if frame is None:
                if self.stop_event.wait(0.5):
                    return (None, None)
            else:
                self._update_config_size(frame)
                roi = region if region is not None else VisionService.right_half_region(frame)
                x, y = self.vision.find_word_on_screen(frame, text, region=roi, **ocr_kwargs)
                if x:
                    return (x, y)
                if self._frame_shows_supercell_login_prompt(frame):
                    msg = f"Multi-run: \"Log in to Supercell ID\" is showing and {text!r} was not found — log in or dismiss that screen, then retry."
                    logger.warning(msg)
                    cb = getattr(self, '_status_callback', None)
                    if cb:
                        cb(msg)
                    raise RuntimeError(msg)
                self._scroll_player_list_with_drag(frame)
                if self.stop_event.wait(0.45):
                    return (None, None)
                if error:
                    logger.warning(f"Timeout waiting for player name OCR match: {text!r}")
                if (time.time() - start) < timeout:
                    continue
        return (None, None)

    def _wait_for_text(self, text, timeout=10, error=True, region=None, **ocr_kwargs):
        """Poll screenshots until OCR finds ``text`` (substring match). Returns click center."""
        start = time.time()
        while (time.time() - start) < timeout:
            self._check_stop()
            frame = self.window.screenshot()
            if frame is None:
                if self.stop_event.wait(0.5):
                    return (None, None)
            else:
                self._update_config_size(frame)
                x, y = self.vision.find_word_on_screen(frame, text, region=region, **ocr_kwargs)
                if x:
                    return (x, y)
                if self.stop_event.wait(0.5):
                    return (None, None)
        if error:
            logger.warning(f"Timeout waiting for OCR text containing {text!r}")
        return (None, None)

    def _dismiss_open_popup(self):
        """Best-effort close of whatever popup is on screen (okay/exit) so the flow underneath is usable again."""
        frame = self.window.screenshot()
        if frame is None:
            return False
        self._update_config_size(frame)
        return self._dismiss_okay_or_exit_on_frame(frame)

    def _ensure_valkyrie_army_from_recipes(self):
        """If Valkyrie army template is missing, load it from Saved Recipes. Returns False on failure."""
        vx, vy = self._wait_for_image('valkarmy.png', timeout=3, error=False)
        if vx:
            return True
        sx, sy = self._wait_for_image('savedrecipes.png')
        if not sx:
            logger.warning('Saved Recipes button not found while ensuring Valkyrie army')
            return False
        self.input.click(sx, sy, pause=0.2)
        rx, ry = self._wait_for_image('valkrecipe.png')
        if not rx:
            logger.warning('Valkyrie recipe template not found')
            self._dismiss_open_popup()
            return False
        ux, uy = self._wait_for_image('use.png', y_anchor=ry, y_slop=200)
        if not ux:
            logger.warning('Use button not found near Valkyrie recipe row')
            self._dismiss_open_popup()
            return False
        self.input.click(ux, uy, pause=0.2)
        if self.stop_event.wait(0.35):
            return False
        vx2, _ = self._wait_for_image('valkarmy.png', timeout=5, error=False)
        if not vx2:
            logger.warning('valkarmy.png still not visible after applying saved recipe')
            return False
        return True

    def _search_region_for_template(self, frame, template, region=None, y_anchor=None, y_slop=200):
        if region is not None:
            return region
        if y_anchor is not None:
            h, w = frame.shape[:2]
            y0 = max(0, (y_anchor - y_slop))
            y1 = min(h, (y_anchor + y_slop))
            return (0, y0, w, (y1 - y0))
        if template in TOP_HALF_BOT_TEMPLATES:
            return VisionService.top_half_region(frame)
        if template in BOTTOM_HALF_BOT_TEMPLATES:
            return VisionService.bottom_half_region(frame)

    def _find_template_once(self, template, region=None, y_anchor=None, y_slop=200, threshold=0.8):
        """One screenshot; match template or return (None, None). No polling."""
        self._check_stop()
        frame = self.window.screenshot()
        if frame is None:
            return (None, None)
        self._update_config_size(frame)
        search_region = self._search_region_for_template(frame, template, region, y_anchor, y_slop)
        return self._match_ui_control(frame, template, threshold=threshold, region=search_region)

    def _match_ui_control(self, frame, template, threshold=0.8, region=None):
        """Prefer existing art, then recognize a current visible navigation label."""
        point = self.vision.find_template(frame, template, threshold=threshold, region=region)
        if point[0] is not None:
            return point
        if template in (*_HOME_VILLAGE_BUILDER_TEMPLATES, 'mbuilder.png'):
            alt = self.vision.find_template(frame, template, threshold=threshold - 0.1, region=region)
            if alt[0] is not None:
                return alt
            return (None, None)
        return find_navigation_fallback(frame, self.vision, template, region=region)

    def _wait_for_any_image(self, templates, timeout=10, error=True, threshold=0.8, region=None, region_from_frame=None):
        """First ordered template match wins (checked left-to-right each frame). Fast template matching with throttled OCR fallback."""
        start = time.time()
        next_ocr_time = start + 1.2
        while (time.time() - start) < timeout:
            self._check_stop()
            frame = self.window.screenshot()
            if frame is None:
                if self.stop_event.wait(0.25):
                    return (None, None)
                continue
            self._update_config_size(frame)
            if self._battle_rewards.handle(frame):
                continue
            search_region = region
            if search_region is None and region_from_frame is not None:
                search_region = region_from_frame(frame)

            # Pass 1: Fast OpenCV template matching across all candidate templates (2ms each)
            for template in templates:
                tpl_region = search_region
                if tpl_region is None:
                    tpl_region = self._search_region_for_template(frame, template, None, None, 200)
                pt = self.vision.find_template(frame, template, threshold=threshold, region=tpl_region)
                if pt[0] is not None:
                    return pt

            # Pass 2: Throttled OCR fallback if template hasn't matched after initial wait
            now = time.time()
            if now >= next_ocr_time:
                next_ocr_time = now + 1.5
                for template in templates:
                    x, y = find_navigation_fallback(frame, self.vision, template, region=search_region)
                    if x:
                        return (x, y)

            if self.stop_event.wait(0.25):
                return (None, None)
        if error:
            logger.warning(f"Timeout waiting for any of {templates}")
        return (None, None)

    def _wait_for_image(self, template, timeout=10, error=True, region=None, y_anchor=None, y_slop=200, threshold=0.8):
        start = time.time()
        next_ocr_time = start + 1.2
        while (time.time() - start) < timeout:
            self._check_stop()
            frame = self.window.screenshot()
            if frame is None:
                if self.stop_event.wait(0.2):
                    return (None, None)
                continue
            self._update_config_size(frame)
            if self._battle_rewards.handle(frame):
                continue
            search_region = self._search_region_for_template(frame, template, region, y_anchor, y_slop)

            # Fast OpenCV template matching first
            x, y = self.vision.find_template(frame, template, threshold=threshold, region=search_region)
            if x is not None:
                return (x, y)

            # Throttled OCR fallback
            now = time.time()
            if now >= next_ocr_time:
                next_ocr_time = now + 1.5
                fx, fy = find_navigation_fallback(frame, self.vision, template, region=search_region)
                if fx is not None:
                    return (fx, fy)

            if self.stop_event.wait(0.25):
                return (None, None)
        if error:
            logger.warning(f"Timeout waiting for {template}")
        return (None, None)
