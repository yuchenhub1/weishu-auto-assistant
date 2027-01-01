"""Offline strategy dialog checks without opening a desktop window."""
import unittest
from unittest.mock import Mock

import strategy_ui as ui


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.app = Mock()
        self.app._is_busy_ui.return_value = False
        self.app._save_config_silent.return_value = True
        self.saved = {'targets':{'远见':120}, 'other':123}
        self.app.strategy = self.saved

    def test_defaults(self):
        ui._commit(self.app,{})
        cfg=self.app.strategy
        self.assertEqual(cfg['targets'], {})
        self.assertEqual((cfg['reserve'],cfg['limit'],cfg['priority']),(0,0,''))
        self.assertTrue(cfg['samples'] and cfg['recovery'])
        self.assertFalse(cfg['last_chance'] or cfg['initial'])
        self.assertEqual(cfg['other'],123)
        self.assertEqual(self.saved['targets'],{'远见':120})

    def test_settings(self):
        ui._commit(self.app,{'targets':{'远见':'','奥术':'999','灵巧':'0','炎':'1'},
            'reserve':'21', 'limit':'40','priority':' 诗怀雅，锡人, 诗怀雅',
            'last_chance':True,'initial':True,'recovery':False,'samples':False})
        cfg=self.app.strategy
        self.assertEqual(cfg['targets'],{'奥术':999,'炎':1})
        self.assertEqual((cfg['reserve'],cfg['limit'],cfg['priority']),(21,40,'诗怀雅,锡人'))
        self.assertTrue(cfg['last_chance'] and cfg['initial'])
        self.assertFalse(cfg['samples'] or cfg['recovery'])
        self.app._save_config_silent.assert_called_once()

    def test_reject_and_rollback(self):
        for bad in ({'targets':{'远见':'1000'}},{'limit':'1.5'},{'reserve':'-1'}):
            with self.assertRaises(ValueError):
                ui._commit(self.app,bad)
            self.assertIs(self.app.strategy,self.saved)
        self.app._save_config_silent.assert_not_called()
        self.app._save_config_silent.return_value=False
        with self.assertRaises(OSError):
            ui._commit(self.app,{})
        self.assertIs(self.app.strategy,self.saved)

    def test_running(self):
        self.app._is_busy_ui.return_value=True
        self.assertFalse(ui.show(self.app))
        with self.assertRaises(ValueError):
            ui._commit(self.app,{})
        self.assertIs(self.app.strategy,self.saved)
        self.app._save_config_silent.assert_not_called()
