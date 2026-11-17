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


if __name__ == '__main__':
    unittest.main()
