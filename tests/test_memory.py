"""Low-memory warning logic, with macOS readings replaced by fixed values."""
import unittest
from unittest.mock import patch

import memory
from memory import GIB, Watch


class MemoryTests(unittest.TestCase):
    def setUp(self):
        for target in ('memory.notify','builtins.print'):
            p = patch(target)
            setattr(self,target.split('.')[1],p.start())
            self.addCleanup(p.stop)

    def forecast(self, tokens, others, watch=None, loaded=False):
        watch = watch or Watch()
        with patch('memory.used',return_value=others*GIB), patch('memory.read',return_value=str(48*GIB)):
            watch.start(tokens,loaded)
        return watch

    def test_forecast_matches_measured_runs(self):
        for tokens,measured in [(8139,23.2),(32686,24.5),(131024,30.4),(255899,38.2)]:
            self.assertAlmostEqual(memory.worker_peak(tokens)/GIB,measured,delta=0.3)
        self.assertIsNone(self.forecast(131024,7.5).warning)
        self.notify.assert_not_called()
        self.assertIn('38 GB',self.forecast(255899,7.5).warning['message'])
        self.notify.assert_called_once()
        # The same small prompt fits normally, but not beside other large apps.
        self.assertIsNone(self.forecast(8139,10).warning)
        self.assertIsNotNone(self.forecast(8139,24).warning)

    def test_no_repeat_warning_for_a_size_that_worked(self):
        watch = self.forecast(166000,16)
        self.assertIsNotNone(watch.warning)
        watch.finished()
        self.assertIsNone(self.forecast(168000,16,watch,loaded=True).warning)
        self.assertIsNotNone(self.forecast(240000,16,watch,loaded=True).warning)
        # A size that ran low is not proven.
        watch = self.forecast(166000,16)
        watch.levels = [20,20,20]
        watch.finished()
        self.assertIsNotNone(self.forecast(166000,16,watch).warning)

    def test_live_level(self):
        def feed(levels):
            watch = Watch()
            for i,level in enumerate(levels):
                with patch('memory.read',return_value=str(level)), patch('memory.time.monotonic',return_value=1000+3*i):
                    watch.poll()
            return watch.warning
        self.assertIsNone(feed([40,35,30,31,30]))
        self.assertIsNone(feed([40,20,35,30]))  # One low reading is not a trend.
        self.assertIsNotNone(feed([30,24,23,22]))

    def test_one_notification_per_period_and_reset(self):
        watch = self.forecast(255899,7.5)
        self.forecast(255899,7.5,watch)
        self.notify.assert_called_once()
        self.assertIsNone(self.forecast(8139,7.5,watch).warning)
        quiet = Watch(notifications=False)
        self.notify.reset_mock()
        self.assertIsNotNone(self.forecast(255899,7.5,quiet).warning)
        self.notify.assert_not_called()

    def test_failures_never_reach_a_request(self):
        watch = Watch()
        with patch('memory.read',side_effect=FileNotFoundError()):
            watch.start(1000,False)
            watch.poll()
        self.assertIsNone(watch.warning)


if __name__=='__main__':
    unittest.main()
