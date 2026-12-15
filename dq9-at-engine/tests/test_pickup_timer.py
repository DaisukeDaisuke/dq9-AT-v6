import unittest
from pathlib import Path

from consumers import Sweep
from pickup_timer import attach_timer, effective_bounds, quiet_window


PROFILES = {1:(30,1,4), 91:(30,1,2), 95:(30,2,2)}
HISTORY = 'new_game_no_pickups_or_reload'


def timer(lo,hi=None,**options):
    return dict(dict(history=HISTORY,effective_ms=[lo,lo if hi is None else hi],
                     max_calls=300000,untracked_ms=0),**options)


class PickupTimerTests(unittest.TestCase):
    def test_closed_bounds_and_untracked_calls(self):
        # Conservative bounds include the last ordinary slot at 30, but
        # also the special slot 99 at 60. Neither endpoint may be skipped.
        for lo,hi in [(4951,1799399),(1806651,3599399),(3608551,5399399)]:
            with self.subTest(lo=lo):
                w = quiet_window(PROFILES,timer(lo,hi-10,untracked_ms=10))
                self.assertEqual(w.quiet_ms,(lo,hi))
                self.assertEqual(w.safe_for_ms,0)
                self.assertIsNone(quiet_window(PROFILES,timer(lo-1)))
                self.assertIsNone(quiet_window(PROFILES,timer(hi+1)))
                self.assertIsNone(quiet_window(PROFILES,timer(lo,hi-10,untracked_ms=11)))
        self.assertIsNone(quiet_window(PROFILES,timer(0)))
        # Both endpoints are quiet but their interior is not.
        self.assertIsNone(quiet_window(PROFILES,timer(3500000,3700000)))

    def test_periods_from_profiles_and_special_cycle(self):
        profiles = {7:(45,1,3)}
        self.assertIsNotNone(quiet_window(profiles,timer(1800000)))
        self.assertIsNone(quiet_window(profiles,timer(2700000)))
        self.assertIsNone(quiet_window(profiles,timer(3600000)))
        self.assertIsNone(quiet_window(profiles,timer(5400000)))

    def test_external_stopwatch_is_not_the_game_clock(self):
        wall = dict(history=HISTORY,elapsed_ms=[4600000,4700000],loss_ms=[5000,950000],untracked_ms=10000)
        self.assertEqual(effective_bounds(wall),(3650000,4695000))
        w = quiet_window(PROFILES,wall)
        self.assertLess(w.quiet_ms[1],5399399)  # no call-count evidence
        self.assertGreater(w.quiet_ms[0],3608551)
        self.assertIsNone(quiet_window(PROFILES,dict(wall,loss_ms=[0,1100000])))
        for bad in (dict(wall,loss_ms=[0,1.0]),dict(wall,history='reload'),
                    dict(wall,effective_ms=[1,1]),dict(wall,loss_ms=[4800000,4800000]),
                    timer(20,19),timer(0,untracked_ms=-1),timer(100,max_calls=1),
                    dict(history=HISTORY,elapsed_ms=[100,200],untracked_ms=0),
                    dict(history=HISTORY,effective_ms=[100,200])):
            with self.assertRaises(ValueError):
                quiet_window(PROFILES,bad)

    def test_actual_float32_sweep_cannot_draw_inside_exclusion(self):
        for pattern in ((0,50,50),(33,34),(1,16,17,50)):
            clock = Sweep(PROFILES)
            clock.tick(0)  # reset 0, origin of effective time
            t = 0
            calls = 0
            while clock.sweep<=30:
                dt = pattern[calls%len(pattern)]
                t += dt
                calls += 1
                draws = clock.tick(dt,special=[0,1])
                if draws!=(0,):
                    self.assertIsNone(quiet_window(PROFILES,timer(t)))
            self.assertLess(calls,300000)
            self.assertIsNotNone(quiet_window(PROFILES,timer(t+10000)))

    def test_example_has_no_implicit_clock_or_duplicate_source(self):
        import json
        root = Path(__file__).resolve().parents[1]/'examples'
        config = json.loads((root/'clocked.json').read_text())
        spec = config['clocked']['sweep']
        self.assertNotIn('timer',spec)
        self.assertNotIn('phases',spec)
        source = root/'pickup-timer.json'
        attach_timer(config,source)
        self.assertIsNotNone(quiet_window(PROFILES,spec['timer']))
        with self.assertRaises(ValueError):
            attach_timer(config,source)
        with self.assertRaises(ValueError):
            attach_timer({},source)
