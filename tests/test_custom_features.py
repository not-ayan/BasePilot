import unittest
from unittest.mock import Mock
import numpy as np
from app.core.bot import Bot
from app.services.loot_ocr import LootOCR
from app.utils.profile_settings_store import ProfileSettings, asdict, load_profile_settings, save_profile_settings


class CustomFeaturesTests(unittest.TestCase):
    def test_profile_settings_custom_fields(self):
        settings = ProfileSettings(
            min_gold_k=500,
            min_elixir_k=600,
            min_dark_elixir=4000,
            filter_dark_elixir=True,
            max_next_skips=30,
            battle_end_delay_s=25,
            loot_match_condition='all',
            secondary_troop_template='barb.png',
            secondary_troop_count=15
        )
        self.assertEqual(settings.min_gold_k, 500)
        self.assertEqual(settings.min_elixir_k, 600)
        self.assertEqual(settings.min_dark_elixir, 4000)
        self.assertTrue(settings.filter_dark_elixir)
        self.assertEqual(settings.max_next_skips, 30)
        self.assertEqual(settings.battle_end_delay_s, 25)
        self.assertEqual(settings.loot_match_condition, 'all')
        self.assertEqual(settings.secondary_troop_template, 'barb.png')
        self.assertEqual(settings.secondary_troop_count, 15)

        d = asdict(settings)
        self.assertEqual(d['min_gold_k'], 500)
        self.assertEqual(d['min_elixir_k'], 600)
        self.assertEqual(d['min_dark_elixir'], 4000)
        self.assertTrue(d['filter_dark_elixir'])
        self.assertEqual(d['max_next_skips'], 30)
        self.assertEqual(d['battle_end_delay_s'], 25)
        self.assertEqual(d['loot_match_condition'], 'all')
        self.assertEqual(d['secondary_troop_template'], 'barb.png')
        self.assertEqual(d['secondary_troop_count'], 15)

        restored = ProfileSettings(**d)
        self.assertEqual(restored.min_gold_k, 500)
        self.assertEqual(restored.min_elixir_k, 600)
        self.assertEqual(restored.min_dark_elixir, 4000)
        self.assertTrue(restored.filter_dark_elixir)
        self.assertEqual(restored.max_next_skips, 30)
        self.assertEqual(restored.battle_end_delay_s, 25)
        self.assertEqual(restored.loot_match_condition, 'all')
        self.assertEqual(restored.secondary_troop_template, 'barb.png')
        self.assertEqual(restored.secondary_troop_count, 15)

    def test_loot_ocr_blank_frame(self):
        ocr = LootOCR()
        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        gold, elixir, de = ocr.read_battle_loot(blank)
        self.assertEqual((gold, elixir, de), (0, 0, 0))

    def test_bot_secondary_troop_propagation(self):
        bot = Bot.__new__(Bot)
        bot.input = Mock()
        bot.vision = Mock()
        bot.config = Mock()
        bot.stop_event = Mock()
        bot._secondary_troop_template = 'super_barb.png'
        bot._secondary_troop_count = 16
        bot._earthquake_method = 1

        strategy = bot._get_strategy(1)
        self.assertEqual(strategy.secondary_template, 'super_barb.png')
        self.assertEqual(strategy.secondary_count, 16)

    def test_capital_return_home_null_safe(self):
        bot = Bot.__new__(Bot)
        bot.vision = Mock()
        bot.vision.find_words_ocr.return_value = []
        self.assertEqual(bot._find_capital_return_home_button(None), (None, None))
        empty_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertEqual(bot._find_capital_return_home_button(empty_frame), (None, None))

    def test_emit_loot_update_with_ledger(self):
        import time
        from app.core.loot_tracker import LootLedger
        from app.utils.common import get_user_app_data_dir
        bot = Bot.__new__(Bot)
        bot._loot_session_start_mono = time.monotonic()
        emitted = []
        bot._loot_callback = lambda *args: emitted.append(args)
        bot._state_callback = lambda payload: None
        bot._builder_base = False
        bot._loot_ledger = LootLedger(get_user_app_data_dir() / 'loot_history')
        # ledger.totals is a list: [0, 0, 0]
        self.assertIsInstance(bot._loot_ledger.totals, list)
        bot._emit_loot_update()
        self.assertEqual(len(emitted), 1)
        self.assertEqual(emitted[0][:3], (0, 0, 0))

    def test_new_hud_numbers_blank_frame_no_value_error(self):
        from app.services.vision import VisionService
        blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # Must return empty list, not raise ValueError: invalid literal for int() with base 10: ''
        result = VisionService._new_hud_numbers(blank)
        self.assertEqual(result, [])

    def test_read_price_digits_blank_image(self):
        from app.services.clash_digits import read_price_digits
        blank = np.zeros((100, 300, 3), dtype=np.uint8)
        res = read_price_digits(blank)
        self.assertIsNone(res)

    def test_vision_find_template_missing_safe(self):
        from app.services.vision import VisionService
        blank = np.zeros((100, 100, 3), dtype=np.uint8)
        pt = VisionService.find_template(blank, 'non_existent_template_xyz.png')
        self.assertEqual(pt, (None, None))
        pt_conf = VisionService.find_template_with_confidence(blank, 'non_existent_template_xyz.png')
        self.assertEqual(pt_conf[:2], (None, None))

    def test_glyph_confidence_psm10_blank(self):
        import math
        from app.services.vision import VisionService
        blank = np.zeros((10, 10), dtype=np.uint8)
        res = VisionService._tesseract_single_glyph_confidence_psm10(blank, 0, 0, 10, 10)
        self.assertTrue(isinstance(res, float))

    def test_detect_village_type_home_via_attack_button(self):
        bot = Bot.__new__(Bot)
        bot.config = Mock()
        bot.vision = Mock()
        bot._find_home_village_builder = Mock(return_value=(None, None))
        def mock_find_template(frame, name, threshold=0.8, region=None):
            if name == 'mbuilder.png':
                return (None, None)
            if name == 'attack.png':
                return (120, 850)
            return (None, None)
        bot.vision.find_template = mock_find_template
        dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertEqual(bot._detect_village_type(dummy), 'home')

    def test_is_village_hud_with_attack_button(self):
        from app.core.ui_navigation import is_village_hud
        vision = Mock()
        def mock_find(frame, name, threshold=0.7, region=None):
            if name == 'attack.png':
                return (100, 800)
            return (None, None)
        vision.find_template = mock_find
        dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertTrue(is_village_hud(dummy, vision))

    def test_battle_prep_visible_uses_template(self):
        bot = Bot.__new__(Bot)
        bot.vision = Mock()
        bot.vision.find_template.return_value = (50, 50)
        dummy = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertTrue(bot._battle_prep_visible(dummy))
        bot.vision.find_template.assert_called_with(dummy, 'surrender.png', threshold=0.7)

    def test_find_build_button_ignores_shop_label(self):
        from types import SimpleNamespace
        from app.core.ui_navigation import find_build_button
        vision = Mock()
        vision.find_template.return_value = (None, None)
        shop_word = SimpleNamespace(text='Shop', left=1700, top=900, width=80, height=30, confidence=95.0)
        vision.find_words_ocr.return_value = [shop_word]
        dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertEqual(find_build_button(dummy, vision), (None, None))

    def test_find_buildings_tab_uses_expanded_region_and_fallback(self):
        from app.core.ui_navigation import find_buildings_tab
        vision = Mock()
        def mock_find(frame, name, threshold=0.8, region=None):
            if name == 'buildings_tab.png':
                return (None, None)
            if name == 'builder.png':
                return (1100, 1000)
            return (None, None)
        vision.find_template = mock_find
        dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertEqual(find_buildings_tab(dummy, vision), (1100, 1000))

    def test_detect_build_menu_canny_fallback_when_filled_rejected(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from app.core.upgrade_menu import detect_build_menu
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # Put a tall tan rectangle (>0.25*fh) so `filled` is non-empty but rejected,
        # plus bright white outline cards below the header so Canny catches them.
        frame[150:700, 1050:1850] = (140, 170, 200)
        frame[200:340, 1100:1820] = (255, 255, 255)
        frame[204:336, 1104:1816] = (40, 40, 40)
        w1 = SimpleNamespace(text='Buildings', left=1200, top=30, width=150, height=30, confidence=90.0)
        w2 = SimpleNamespace(text='&', left=1360, top=30, width=20, height=30, confidence=90.0)
        w3 = SimpleNamespace(text='Heroes', left=1390, top=30, width=120, height=30, confidence=90.0)
        with patch('app.core.upgrade_menu.VisionService.find_words_ocr', return_value=[w1, w2, w3]):
            layout = detect_build_menu(frame)
        self.assertIsNotNone(layout)
        self.assertGreaterEqual(len(layout.cards), 1)

    def test_is_wall_row_variants(self):
        from app.core.upgrade_menu import UpgradeRow, is_wall_row
        for label in ('Wall', 'Walls', 'Wall x12', 'Wail', 'Wal1'):
            row = UpgradeRow(label, 'other', 1000000, 'gold', True, (100, 200), 200)
            self.assertTrue(is_wall_row(row), f'Expected {label!r} to be recognized as wall row')
        cannon = UpgradeRow('Cannon', 'other', 1000000, 'gold', True, (100, 200), 200)
        self.assertFalse(is_wall_row(cannon))

    def test_should_upgrade_walls_uses_partial_hud_fallback(self):
        from unittest.mock import patch
        bot = Bot.__new__(Bot)
        bot.window = Mock()
        bot.window.screenshot.return_value = np.zeros((1080, 1920, 3), dtype=np.uint8)
        bot.config = Mock()
        bot.stop_event = Mock()
        bot._wall_upgrade_threshold = 10000000
        bot._read_hud_triplet_stable = Mock(return_value=None)
        with patch('app.core.bot.VisionService.find_active_hgoldfull', return_value=(None, None)), \
             patch('app.core.bot.VisionService.find_active_helixirfull', return_value=(None, None)), \
             patch('app.core.bot.read_hud_resources_stable', return_value=(12500000, None, None)):
            self.assertTrue(bot._should_upgrade_walls())

    def test_find_words_ocr_query_none_and_filter(self):
        from unittest.mock import patch
        from app.services.vision import VisionService
        fake_data = {
            'text': ['', 'Buildings', 'Heroes'],
            'conf': ['95', '92', '94'],
            'left': [0, 10, 100],
            'top': [0, 10, 10],
            'width': [1, 80, 70],
            'height': [1, 20, 20],
        }
        img = np.zeros((100, 300, 3), dtype=np.uint8)
        with patch('app.services.vision.pytesseract.image_to_data', return_value=fake_data):
            all_words = VisionService.find_words_ocr(img, preprocess=False)
            self.assertEqual([w.text for w in all_words], ['Buildings', 'Heroes'])
            filtered = VisionService.find_words_ocr(img, query='hero', preprocess=False)
            self.assertEqual([w.text for w in filtered], ['Heroes'])

    def test_new_hud_numbers_dollar_alias(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from app.services.vision import VisionService
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        w1 = SimpleNamespace(text='28', left=10, top=5, width=20, height=15, confidence=95.0)
        w2 = SimpleNamespace(text='165', left=35, top=5, width=30, height=15, confidence=92.0)
        w3 = SimpleNamespace(text='$93', left=70, top=5, width=30, height=15, confidence=94.0)
        with patch('app.services.vision.VisionService.find_words_ocr', return_value=[w1, w2, w3]), \
             patch('app.services.clash_digits.read_price_digits', return_value=None):
            groups = VisionService._new_hud_numbers(img, allow_partial=True)
        self.assertEqual([g.text for g in groups], ['28165593', '28165593'])

    def test_find_upgrade_more_button_stacked_ocr(self):
        from types import SimpleNamespace
        bot = Bot.__new__(Bot)
        bot.vision = Mock()
        bot.vision.find_template.return_value = (None, None)
        upg = SimpleNamespace(text='Upgrade', left=604, top=821, width=86, height=16, confidence=96.0)
        more = SimpleNamespace(text='More', left=620, top=840, width=52, height=13, confidence=96.0)
        bot.vision.find_words_ocr.return_value = [upg, more]
        dummy = np.zeros((996, 1771, 3), dtype=np.uint8)
        pt = bot._find_upgrade_more_button(dummy)
        self.assertEqual(pt[0], 646)
        self.assertIsNotNone(pt[1])

    def test_upgrade_single_wall_from_bar_prefers_affordable_and_skips_red(self):
        from types import SimpleNamespace
        bot = Bot.__new__(Bot)
        bot.input = Mock()
        bot.window = Mock()
        bot.vision = Mock()
        bot.vision.find_template.return_value = (None, None)
        frame = np.zeros((996, 1771, 3), dtype=np.uint8)
        # Cost line y0..y1 for uw.top=831 is ~749..779
        # Gold affordable patch around x=746..832 -> yellow BGR=(0, 220, 220), no red
        frame[752:775, 810:850] = (0, 210, 230)
        # Elixir unaffordable patch around x=889..975 -> bright red BGR=(0, 0, 240)
        frame[752:775, 895:950] = (0, 0, 240)
        more_upg = SimpleNamespace(text='Upgrade', left=604, top=821, width=86, height=16, confidence=96.0)
        more_txt = SimpleNamespace(text='More', left=620, top=840, width=52, height=13, confidence=96.0)
        gold_upg = SimpleNamespace(text='Upgrade', left=746, top=831, width=86, height=15, confidence=95.0)
        elix_upg = SimpleNamespace(text='Upgrade', left=889, top=831, width=86, height=15, confidence=95.0)
        bot.vision.find_words_ocr.return_value = [more_upg, more_txt, gold_upg, elix_upg]
        bot.window.screenshot.return_value = frame
        self.assertTrue(bot._upgrade_single_wall_from_bar(frame))
        clicked = bot.input.click.call_args[0]
        self.assertEqual(clicked[0], 789)

    def test_find_wall_card_in_panel_skips_red_prefers_affordable(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from app.core.upgrade_menu import BuildMenuLayout, find_wall_card_in_panel
        frame = np.zeros((996, 1771, 3), dtype=np.uint8)
        # Red price in card 0
        frame[700:730, 1560:1730] = (0, 0, 230)
        # White/non-red price in card 1
        frame[780:810, 1560:1730] = (230, 230, 230)
        layout = BuildMenuLayout(cards=((1306, 669, 452, 63), (1306, 745, 458, 66)), title_bottom=41)
        w1 = SimpleNamespace(text='Wall', left=1380, top=680, width=50, height=16, confidence=95.0)
        w2 = SimpleNamespace(text='Wall', left=1380, top=756, width=50, height=16, confidence=95.0)
        with patch('app.core.upgrade_menu.VisionService.find_words_ocr', return_value=[w1, w2]):
            pt = find_wall_card_in_panel(frame, layout)
        self.assertEqual(pt, (1466, 778))

    def test_wall_button_strip_roi_bounds_to_row(self):
        from app.core.bot import Bot
        from app.services.vision import UpgradeCostIconRedness, UpgradeCostRednessPair

        bot = Bot.__new__(Bot)
        frame = np.zeros((575, 1024, 3), dtype=np.uint8)
        gold_slot = UpgradeCostIconRedness(
            template='multiupgrade.png',
            found=True,
            match_confidence=0.82,
            redness=0.0,
            cost_roi_xywh=(402, 417, 64, 15),
            center=(434, 441),
        )
        elixir_slot = UpgradeCostIconRedness(
            template='multiupgrade.png',
            found=True,
            match_confidence=0.80,
            redness=0.0,
            cost_roi_xywh=(470, 417, 64, 15),
            center=(502, 441),
        )
        pair = UpgradeCostRednessPair(gold=gold_slot, elixir=elixir_slot)
        roi = bot._wall_button_strip_roi(frame, pair)
        self.assertIsNotNone(roi)
        x0, top, w, strip_h = roi
        self.assertGreaterEqual(x0, 0)
        self.assertEqual(x0 + w, gold_slot.center[0])
        self.assertLessEqual(strip_h, int(frame.shape[0] * 0.095))
        self.assertLess(top + strip_h, frame.shape[0] - 50)

    def test_upgrade_walls_pick_resource_and_okay_clicks_low_thresh_okay(self):
        import threading
        from unittest.mock import MagicMock, patch
        from app.core.bot import Bot
        from app.services.vision import UpgradeCostIconRedness, UpgradeCostRednessPair, VisionService

        bot = Bot.__new__(Bot)
        bot.config = MagicMock()
        bot.window = MagicMock()
        bot.input = MagicMock()
        bot.vision = VisionService()
        bot.stop_event = threading.Event()
        bot.running = True
        bot._loot_prioritise = 'both'
        bot._update_config_size = MagicMock()
        bot._deselect_wall_ui = MagicMock()

        frame = np.zeros((575, 1024, 3), dtype=np.uint8)
        bot.window.screenshot.return_value = frame
        gold_slot = UpgradeCostIconRedness(
            template='multiupgrade.png',
            found=True,
            match_confidence=0.82,
            redness=0.05,
            cost_roi_xywh=(402, 417, 64, 15),
            center=(434, 441),
        )
        elixir_slot = UpgradeCostIconRedness(
            template='multiupgrade.png',
            found=True,
            match_confidence=0.80,
            redness=0.02,
            cost_roi_xywh=(470, 417, 64, 15),
            center=(502, 441),
        )
        pair = UpgradeCostRednessPair(gold=gold_slot, elixir=elixir_slot)

        bot._wall_batch_state = MagicMock(return_value=(frame, (373, 445)))
        bot._wait_for_image = MagicMock(return_value=(609, 350))

        with (
            patch('app.core.bot.time.sleep'),
            patch('app.core.bot.VisionService.upgrade_cost_redness_by_resource_icons', return_value=pair),
        ):
            bot._upgrade_walls_pick_resource_and_okay()

        click_coords = [call.args[:2] for call in bot.input.click.call_args_list]
        self.assertIn(elixir_slot.center, click_coords)
        self.assertNotIn(gold_slot.center, click_coords)
        self.assertIn((609, 350), click_coords)
        self.assertTrue(bot._wait_for_image.called)
        wait_args, wait_kwargs = bot._wait_for_image.call_args
        self.assertEqual(wait_args[0], 'okay.png')
        self.assertAlmostEqual(wait_kwargs.get('threshold'), 0.65)

    def test_find_wall_card_in_panel_prefers_batch_wall_row_over_single(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from app.core.upgrade_menu import BuildMenuLayout, find_wall_card_in_panel

        frame = np.zeros((996, 1771, 3), dtype=np.uint8)
        # Both cards affordable (non-red price areas)
        frame[680:725, 1560:1730] = (230, 230, 230)
        frame[760:805, 1560:1730] = (230, 230, 230)
        layout = BuildMenuLayout(cards=((1306, 669, 452, 63), (1306, 745, 458, 66)), title_bottom=41)
        w1 = SimpleNamespace(text='Wall', left=1380, top=680, width=50, height=16, confidence=95.0)
        w2 = SimpleNamespace(text='Wall', left=1380, top=756, width=50, height=16, confidence=95.0)
        w3 = SimpleNamespace(text='x', left=1436, top=756, width=12, height=16, confidence=94.0)
        w4 = SimpleNamespace(text='20', left=1452, top=756, width=28, height=16, confidence=94.0)
        with patch('app.core.upgrade_menu.VisionService.find_words_ocr', return_value=[w1, w2, w3, w4]):
            pt = find_wall_card_in_panel(frame, layout)
        self.assertEqual(pt, (1466, 778))

    def test_upgrade_single_wall_from_bar_confirms_via_confirm_label(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from app.core.bot import Bot

        bot = Bot.__new__(Bot)
        bot.input = Mock()
        bot.window = Mock()
        bot.vision = Mock()
        bot.vision.find_template.return_value = (None, None)
        frame = np.zeros((996, 1771, 3), dtype=np.uint8)
        frame[752:775, 895:950] = (220, 40, 220)  # pink/elixir resource icon patch
        elix_upg = SimpleNamespace(text='Upgrade', left=889, top=831, width=86, height=15, confidence=95.0)
        confirm_word = SimpleNamespace(text='Confirm', left=1230, top=815, width=90, height=24, confidence=92.0)
        bot.vision.find_words_ocr.side_effect = [[elix_upg], [confirm_word]]
        bot.window.screenshot.return_value = frame
        with patch('app.core.bot.time.sleep'):
            self.assertTrue(bot._upgrade_single_wall_from_bar(frame))
        coords = [call.args[:2] for call in bot.input.click.call_args_list]
        self.assertEqual(coords[0], (932, 812))
        self.assertEqual(coords[1], (1275, 827))

    def test_upgrade_cost_redness_pairs_single_narrow_button_without_splitting(self):
        from unittest.mock import patch
        from app.services.vision import VisionService

        frame = np.zeros((575, 1024, 3), dtype=np.uint8)
        # Put pink/magenta elixir drop pixels near right edge of the Elixir button at x=622, y=431
        frame[405:428, 646:670] = (220, 40, 220)
        # Put red price pixels at cost ROI above Gold slot at x=545 (~76 px left of 622)
        frame[410:428, 535:590] = (0, 0, 230)
        with patch('app.services.vision.VisionService._find_template_matches', side_effect=[[(622, 431, 34, 12, 0.80)], [], []]):
            pair = VisionService.upgrade_cost_redness_by_resource_icons(frame, match_threshold=0.78)
        self.assertTrue(pair.gold.found)
        self.assertTrue(pair.elixir.found)
        self.assertGreater(pair.elixir.center[0] - pair.gold.center[0], 60)
        self.assertGreater(pair.gold.redness, 0.5)
        self.assertLess(pair.elixir.redness, 0.1)

    def test_loot_ledger_records_confirmed_loot_and_bonus(self):
        from app.core.loot_tracker import LootLedger

        ledger = LootLedger()
        ledger.begin()
        self.assertTrue(ledger.finish((709127, 693583, 9211), bonus=(100000, 100000, 1000)))
        self.assertEqual(ledger.totals, [809127, 793583, 10211])
        self.assertEqual(ledger.known, [1, 1, 1])
        self.assertEqual(ledger.complete, 1)

    def test_open_builder_popup_prefers_build_button_before_tabs(self):
        from unittest.mock import Mock, patch
        from app.core.upgrade_menu import BuildMenuLayout
        from app.core.upgrader import UpgradeAdvisor

        stop_event = Mock()
        stop_event.wait.return_value = False
        window = Mock()
        frame = np.zeros((1002, 1846, 3), dtype=np.uint8)
        window.screenshot.return_value = frame
        vision = Mock()
        vision.find_template.return_value = (None, None)
        input_svc = Mock()
        config = Mock()
        config.aspect_key = '16_9'
        config.scale_point.return_value = (1500, 500)

        advisor = UpgradeAdvisor(window, input_svc, vision, config, stop_event)
        panel_layout = BuildMenuLayout(cards=((1340, 80, 460, 66),), title_bottom=41)
        with (
            patch('app.core.upgrader.detect_build_menu', side_effect=[None, panel_layout]),
            patch('app.core.upgrader.find_build_button', return_value=(1700, 900)),
            patch('app.core.upgrader.find_buildings_tab', return_value=(815, 523)) as mock_tabs,
        ):
            self.assertTrue(advisor._open_builder_popup())
        mock_tabs.assert_not_called()
        click_coords = [call.args[:2] for call in input_svc.click.call_args_list]
        self.assertIn((1700, 900), click_coords)
        self.assertNotIn((815, 523), click_coords)

    def test_remove_one_wall_waits_for_settled_batch_when_remove_disappears_after_click(self):
        from unittest.mock import MagicMock, patch
        from app.core.bot import Bot
        from app.services.vision import UpgradeCostIconRedness, UpgradeCostRednessPair

        bot = Bot.__new__(Bot)
        bot.input = MagicMock()
        bot.vision = MagicMock()
        bot.stop_event = MagicMock()
        bot.stop_event.wait.return_value = False

        frame = np.zeros((575, 1024, 3), dtype=np.uint8)
        red_pair = UpgradeCostRednessPair(
            gold=UpgradeCostIconRedness('multiupgrade.png', True, 0.8, 0.45, (402, 417, 64, 15), (434, 441)),
            elixir=UpgradeCostIconRedness('multiupgrade.png', True, 0.8, 0.45, (470, 417, 64, 15), (502, 441)),
        )
        settled_pair = UpgradeCostRednessPair(
            gold=UpgradeCostIconRedness('multiupgrade.png', True, 0.8, 0.0, (402, 417, 64, 15), (434, 441)),
            elixir=UpgradeCostIconRedness('multiupgrade.png', True, 0.8, 0.45, (470, 417, 64, 15), (502, 441)),
        )
        bot._wall_batch_state = MagicMock(side_effect=[(frame, red_pair), (frame, red_pair), (frame, settled_pair)])
        with (
            patch('app.core.bot.VisionService.find_active_removewall', side_effect=[(295, 445), (None, None), (None, None)]),
            patch('app.core.bot.find_ui_label', return_value=(None, None)),
        ):
            _, out_pair = bot._remove_one_wall(frame, red_pair, (266, 422, 168, 54), 'test')
        self.assertEqual(out_pair.gold.redness, 0.0)

    def test_wall_remove_button_rois_covers_5button_and_4button_layouts(self):
        from app.core.bot import Bot
        from app.services.vision import UpgradeCostIconRedness, UpgradeCostRednessPair

        bot = Bot.__new__(Bot)
        frame = np.zeros((573, 1024, 3), dtype=np.uint8)
        pair = UpgradeCostRednessPair(
            gold=UpgradeCostIconRedness('multiupgrade.png', True, 0.8, 0.45, (560, 418, 64, 15), (601, 438)),
            elixir=UpgradeCostIconRedness('multiupgrade.png', True, 0.8, 0.45, (636, 418, 64, 15), (677, 438)),
        )
        slots = bot._wall_remove_button_rois(frame, pair)
        self.assertEqual(len(slots), 2)
        s2_tpl, _ = slots[0]  # 5-button (-1 Remove Wall at ~387 = gold_cx - 0.209*fw)
        s1_tpl, _ = slots[1]  # 4-button (-1 Remove Wall at ~463 = gold_cx - 0.135*fw)
        self.assertLessEqual(s2_tpl[0], 387)
        self.assertGreaterEqual(s2_tpl[0] + s2_tpl[2], 387)
        self.assertLessEqual(s1_tpl[0], 463)
        self.assertGreaterEqual(s1_tpl[0] + s1_tpl[2], 463)

    def test_upgrade_walls_zooms_out_after_wall_upgrade(self):
        from unittest.mock import MagicMock, patch
        from app.core.bot import Bot, _VILLAGE_ZOOM_OUT_CLICKS

        bot = Bot.__new__(Bot)
        bot.input = MagicMock()
        bot.window = MagicMock()
        bot.vision = MagicMock()
        bot.stop_event = MagicMock()
        bot.stop_event.is_set.return_value = False
        bot.stop_event.wait.return_value = False
        bot.config = MagicMock()
        bot.config.aspect_key = '16_9'
        bot.config.get_point.return_value = (1350, 1410)
        bot.config.scale_point.return_value = (700, 700)
        bot.config.scale_scalar.return_value = 30
        bot._advisor = MagicMock()
        bot._advisor._open_builder_popup.return_value = True

        frame = np.zeros((996, 1771, 3), dtype=np.uint8)
        bot.window.screenshot.return_value = frame
        bot.vision.find_template.return_value = (100, 800)  # attack.png visible after deselect

        with (
            patch.object(bot, '_find_wall_row_once', return_value=(frame, (1500, 620))),
            patch.object(bot, '_upgrade_walls_after_wall_click', return_value=True),
            patch.object(bot, '_dismiss_open_popup'),
            patch.object(bot, '_update_config_size'),
        ):
            self.assertTrue(bot._upgrade_walls())

        bot.input.scroll.assert_called_once_with(700, 700, _VILLAGE_ZOOM_OUT_CLICKS)

    def test_upgrade_walls_skips_zoom_out_when_no_wall_row_found(self):
        from unittest.mock import MagicMock, patch
        from app.core.bot import Bot

        bot = Bot.__new__(Bot)
        bot.input = MagicMock()
        bot.window = MagicMock()
        bot.vision = MagicMock()
        bot.stop_event = MagicMock()
        bot.stop_event.is_set.return_value = False
        bot.stop_event.wait.return_value = False
        bot.config = MagicMock()
        bot.config.get_point.return_value = (1350, 1410)
        bot.config.scale_point.return_value = (700, 700)
        bot._advisor = MagicMock()
        bot._advisor._open_builder_popup.return_value = True

        frame = np.zeros((996, 1771, 3), dtype=np.uint8)
        sig = np.zeros((64, 64), dtype=np.float32)
        bot.window.screenshot.return_value = frame
        bot.vision.find_template.return_value = (100, 800)

        with (
            patch.object(bot, '_find_wall_row_once', return_value=(frame, None)),
            patch.object(bot, '_wall_menu_signature', return_value=sig),
            patch.object(bot, '_wall_menu_scroll_point', return_value=(1305, 605)),
            patch.object(bot, '_dismiss_open_popup'),
            patch.object(bot, '_update_config_size'),
        ):
            self.assertFalse(bot._upgrade_walls())

        # Only menu-list scrolling happened; no village zoom-out scroll at (700, 700).
        zoom_calls = [c for c in bot.input.scroll.call_args_list if c.args[:2] == (700, 700)]
        self.assertEqual(zoom_calls, [])

    def test_zoom_out_village_respects_stop_event(self):
        from unittest.mock import MagicMock
        from app.core.bot import Bot

        bot = Bot.__new__(Bot)
        bot.input = MagicMock()
        bot.config = MagicMock()
        bot.stop_event = MagicMock()
        bot.stop_event.is_set.return_value = True

        bot._zoom_out_village()
        bot.input.scroll.assert_not_called()

    def test_return_home_skips_okay_wait_when_returnhome_already_visible(self):
        from unittest.mock import MagicMock, patch
        from app.core.bot import Bot

        bot = Bot.__new__(Bot)
        bot.input = MagicMock()
        bot.window = MagicMock()
        bot.vision = MagicMock()
        bot.stop_event = MagicMock()
        bot.stop_event.is_set.return_value = False
        bot.stop_event.wait.return_value = False
        bot.config = MagicMock()
        bot.config.aspect_key = '16_9'
        bot._battle_rewards = MagicMock()
        bot._battle_rewards.handle.return_value = False
        bot._loot_ledger = None

        frame = np.zeros((996, 1771, 3), dtype=np.uint8)
        bot.window.screenshot.return_value = frame
        # returnhome.png is immediately on screen on frame 0; okay.png never appears.
        bot.vision.find_template.side_effect = lambda f, tpl, **kw: (885, 860) if tpl == 'returnhome.png' else (None, None)

        with (
            patch.object(bot, '_update_config_size'),
            patch.object(bot, '_detect_village_type', return_value='home'),
            patch.object(bot, '_wait_for_image') as mock_wait_img,
        ):
            saw_okay = bot._return_home()

        mock_wait_img.assert_not_called()
        self.assertFalse(saw_okay)
        bot.input.click.assert_called_once_with(885, 860, pause=0.1)

    def test_return_home_clicks_okay_then_returnhome(self):
        from unittest.mock import MagicMock, patch
        from app.core.bot import Bot

        bot = Bot.__new__(Bot)
        bot.input = MagicMock()
        bot.window = MagicMock()
        bot.vision = MagicMock()
        bot.stop_event = MagicMock()
        bot.stop_event.is_set.return_value = False
        bot.stop_event.wait.return_value = False
        bot.config = MagicMock()
        bot.config.aspect_key = '16_9'
        bot._battle_rewards = MagicMock()
        bot._battle_rewards.handle.return_value = False
        bot._loot_ledger = None

        frame = np.zeros((996, 1771, 3), dtype=np.uint8)
        bot.window.screenshot.return_value = frame
        # Frame 1: okay.png visible; Frame 2: returnhome.png visible.
        calls = {'n': 0}

        def _fake_tpl(f, tpl, **kw):
            if tpl == 'returnhome.png':
                calls['n'] += 1
                return (885, 860) if calls['n'] >= 2 else (None, None)
            if tpl == 'okay.png':
                return (1050, 620) if calls['n'] == 1 else (None, None)
            return (None, None)

        bot.vision.find_template.side_effect = _fake_tpl
        with (
            patch.object(bot, '_update_config_size'),
            patch.object(bot, '_detect_village_type', return_value='home'),
        ):
            saw_okay = bot._return_home()

        self.assertTrue(saw_okay)
        self.assertEqual([c.args[:2] for c in bot.input.click.call_args_list], [(1050, 620), (885, 860)])

    def test_record_raid_result_stops_early_when_partial_loot_stabilizes_or_unreadable(self):
        from unittest.mock import MagicMock, patch
        from app.core.bot import Bot
        from app.core.loot_tracker import LootLedger

        bot = Bot.__new__(Bot)
        bot.window = MagicMock()
        bot.vision = MagicMock()
        bot.stop_event = MagicMock()
        bot.stop_event.is_set.return_value = False
        bot.stop_event.wait.return_value = False
        frame = np.zeros((996, 1771, 3), dtype=np.uint8)
        bot.window.screenshot.return_value = frame

        # Case 1: DE missing (None) and no bonus panel — should stop after 2 frames, not 7.
        bot._loot_ledger = LootLedger()
        bot._loot_ledger.begin()
        with (
            patch.object(bot, '_emit_loot_update'),
            patch('app.core.bot.read_raid_result', return_value=(500000, 400000, None)) as mock_loot,
            patch('app.core.bot.read_raid_bonus', return_value=None) as mock_bonus,
        ):
            bot._record_raid_result(frame)
        self.assertEqual(mock_loot.call_count, 2)
        self.assertEqual(mock_bonus.call_count, 2)
        self.assertEqual(bot._loot_ledger.totals, [500000, 400000, 0])

        # Case 2: Unreadable summary ('You got' missing) — should stop after 2 frames, not 7.
        bot._loot_ledger = LootLedger()
        bot._loot_ledger.begin()
        with (
            patch.object(bot, '_emit_loot_update'),
            patch('app.core.bot.read_raid_result', return_value=None) as mock_loot_none,
            patch('app.core.bot.read_raid_bonus', return_value=None),
        ):
            bot._record_raid_result(frame)
        self.assertEqual(mock_loot_none.call_count, 2)

    def test_read_amount_stops_early_on_two_agreeing_ocr_passes(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from app.core.loot_tracker import _read_amount

        crop = np.zeros((40, 120, 3), dtype=np.uint8)
        vision = MagicMock()
        word = SimpleNamespace(text='709127', left=5, confidence=95.0)
        vision.find_words_ocr.return_value = [word]
        self.assertEqual(_read_amount(crop, 50000000, vision), 709127)
        self.assertEqual(vision.find_words_ocr.call_count, 2)

    def test_resolve_aspect_key_accepts_laptop_gpg_window_ratios(self):
        from app.config import ASPECT_16_10, ASPECT_16_9, resolve_aspect_key

        self.assertEqual(resolve_aspect_key(949, 519), ASPECT_16_9)
        self.assertEqual(resolve_aspect_key(1271, 688), ASPECT_16_9)
        self.assertEqual(resolve_aspect_key(2560, 1440), ASPECT_16_9)
        self.assertEqual(resolve_aspect_key(2560, 1600), ASPECT_16_10)
        self.assertIsNone(resolve_aspect_key(800, 600))
        self.assertIsNone(resolve_aspect_key(2560, 1080))

    def test_laptop_wall_mode_rois_target_two_row_3x2_grid(self):
        from app.core.bot import Bot
        from app.services.vision import UpgradeCostIconRedness, UpgradeCostRednessPair

        bot = Bot.__new__(Bot)
        bot._laptop_wall_mode = True
        frame = np.zeros((519, 949, 3), dtype=np.uint8)
        pair = UpgradeCostRednessPair(
            gold=UpgradeCostIconRedness('multiupgrade.png', True, 0.65, 0.58, (244, 428, 30, 8), (259, 448)),
            elixir=UpgradeCostIconRedness('multiupgrade.png', True, 0.65, 0.0, (318, 428, 30, 8), (333, 448)),
        )
        add_roi = bot._wall_button_strip_roi(frame, pair)
        rem_slots = bot._wall_remove_button_rois(frame, pair)
        self.assertEqual(len(rem_slots), 1)
        rem_roi = rem_slots[0][0]
        # +1 Add Wall (421, 384) sits directly above Wall Ring in column 2 top row
        self.assertLessEqual(add_roi[0], 421)
        self.assertGreaterEqual(add_roi[0] + add_roi[2], 421)
        self.assertLessEqual(add_roi[1], 384)
        self.assertGreaterEqual(add_roi[1] + add_roi[3], 384)
        # -1 Remove Wall (271, 384) sits directly above Gold in column 0 top row
        self.assertLessEqual(rem_roi[0], 271)
        self.assertGreaterEqual(rem_roi[0] + rem_roi[2], 271)
        self.assertLessEqual(rem_roi[1], 384)
        self.assertGreaterEqual(rem_roi[1] + rem_roi[3], 384)

    def test_laptop_wall_mode_propagated_from_bot_start(self):
        from unittest.mock import MagicMock, patch
        from app.core.bot import Bot

        bot = Bot.__new__(Bot)
        bot.window = MagicMock()
        bot.window.find_window.return_value = True
        bot.stop_event = MagicMock()
        bot._loot_ledger = None
        bot._loot_callback = None
        bot._state_callback = None
        bot._status_callback = None
        bot._loot_session_start_mono = 0
        with (
            patch.object(bot, '_reset_loot_session'),
            patch.object(bot, '_emit_loot_update'),
            patch.object(bot, '_ensure_correct_village'),
            patch.object(bot, '_run_loop'),
        ):
            bot.start(0, 10, upgrade_walls=True, laptop_wall_mode=True)
        self.assertTrue(bot._laptop_wall_mode)


if __name__ == '__main__':
    unittest.main()
