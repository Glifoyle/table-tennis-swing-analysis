"""Regression tests for board sampling. No camera files needed."""

import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tools.qa import check_shot as qa


def fake_sample(left, right, offset, pattern, t):
    # With the middle pose first, greedy deduplication would lose both neighbours.
    a = np.array([[t * 15, 0.0], [t * 15, 10.0]])
    return t, a, None if t == 4 else a.copy(), 31 if t == 3 else 30


class BoardScanTests(unittest.TestCase):
    def test_cli_defaults_and_overrides(self):
        for options, expected in [
            ([], (0.5, None, qa.DEFAULT_WORKERS)),
            (["--limit", "90", "--every", "1", "--workers", "1"], (1, 90, 1)),
        ]:
            with patch.object(sys, "argv", ["check_shot", "shot", "L", "R", *options]), \
                    patch.object(qa, "check_shot", return_value=0) as run, self.assertRaises(SystemExit):
                qa.main()
            args = run.call_args.args[0]
            self.assertEqual((args.every, args.limit, args.workers), expected)

    def test_bad_arguments_do_not_start_a_scan(self):
        for option, value in [("--every", "0"), ("--every", "nan"), ("--limit", "-1"), ("--workers", "0")]:
            with patch.object(sys, "argv", ["check_shot", "shot", "L", "R", option, value]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                qa.main()
            self.assertEqual(error.exception.code, 2)

    def test_overlap_and_exclusive_end(self):
        self.assertEqual(len(qa.board_times(199.365, 200.9, 3.825, 0.5, None)), 391)
        self.assertEqual(qa.board_times(10, 2, 1.25, 0.5, None), [1.75, 2.25, 2.75])
        self.assertEqual(qa.board_times(10, 3, -1, 0.5, None), [0.5, 1, 1.5])
        self.assertEqual(qa.board_times(10, 10, 1, 1, 3.5), [1.5, 2.5])
        self.assertEqual(qa.board_times(1, 10, 2, 0.5, None), [])

    def test_synchronised_pair_and_motion_probe(self):
        corners = np.array([[0., 0.], [10., 0.]])
        with patch.object(qa, "chessboard_corners", side_effect=[corners, corners, corners + [3, 0]]) as read:
            _, _, _, speed = qa.chessboard_sample("L", "R", 3.825, (7, 4), 4.325)
        self.assertEqual([call.args[0] for call in read.call_args_list], ["L", "R", "L"])
        np.testing.assert_allclose([call.args[1] for call in read.call_args_list], [4.325, 0.5, 4.425])
        self.assertAlmostEqual(speed, 30)

    def test_corner_detection_is_independent_of_prior_opencv_random_state(self):
        def random_corners(*args):
            points = np.empty((4, 2), dtype=np.float32)
            return qa.cv2.randu(points, 0, 100)

        with patch.object(qa, "chessboard_corners", random_corners):
            qa.cv2.setRNGSeed(123)
            first = qa.chessboard_sample("L", "R", 0, (7, 4), 1)
            qa.cv2.setRNGSeed(456)
            second = qa.chessboard_sample("L", "R", 0, (7, 4), 1)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)

    def test_no_board_or_no_overlap_does_not_start_processes(self):
        args = SimpleNamespace(board="none", every=0.5, limit=None, pattern_size=(7, 4))
        metas = {"left": {"duration": 1}, "right": {"duration": 3}}
        with patch.object(qa, "ordered_scan") as scan, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(qa.board_section("L", "R", 0, metas, args), 0)
            for args.board in ("chessboard", "charuco"):
                self.assertEqual(qa.board_section("L", "R", 2, metas, args), 1)
            scan.assert_not_called()

    def test_charuco_uses_the_same_instant_for_both_cameras(self):
        args = SimpleNamespace(workers=1, max_scale=3)
        with patch.object(qa, "scan_board") as scan, contextlib.redirect_stdout(io.StringIO()):
            scan.side_effect = lambda view, max_scale: ([(t, 20) for t in view[1]], 24)
            self.assertEqual(qa.charuco_section("L", "R", 1.25, [1.75, 2.25], args), 0)
            self.assertEqual([call.args[0] for call in scan.call_args_list],
                             [("L", [1.75, 2.25]), ("R", [0.5, 1.0])])

    @patch.object(qa, "chessboard_sample", fake_sample)
    def test_serial_and_parallel_keep_order_and_pose_thresholds(self):
        for workers in (1, 2):
            found, shared, count = qa.scan_chessboard("L", "R", 0, range(5), (7, 4), 30, workers)
            self.assertEqual([a[0, 0] for a in found["left"]], [0, 15, 30, 45, 60])
            self.assertEqual(len(found["right"]), 4)
            self.assertEqual(shared, [(0, 30), (1, 30), (2, 30), (3, 31)])
            self.assertEqual(count, 2)


if __name__ == "__main__":
    unittest.main()
