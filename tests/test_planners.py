"""Small synthetic checks for the two NumPy planners. ROS is not needed."""
from pathlib import Path
import math
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ros2_ws" / "src" / "sb3"))
from astar_planner import OccupancyGrid, astar_search
from dwa_planner import DWAPlanner


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.grid = OccupancyGrid(-4, 4, -4, 4, 0.25)
        self.grid.grid.fill(self.grid.FREE)

    def test_open_route(self):
        route = astar_search(self.grid, -2, 0, 2, 0)
        self.assertIsNotNone(route)
        self.assertLess(math.dist(route[-1], (2, 0)), self.grid.resolution)

    def test_barrier(self):
        gx, _ = self.grid.world_to_grid(0, 0)
        self.grid.grid[:, gx] = self.grid.OCCUPIED
        self.assertIsNone(astar_search(self.grid, -2, 0, 2, 0))

    def test_goal_stop(self):
        v, w = DWAPlanner().plan((0, 0), 0, (0, 0), np.full(64, np.inf), (0.01, 0))
        self.assertEqual((v, w), (0, 0))

    def test_velocity_limits(self):
        planner = DWAPlanner()
        v, w = planner.plan((0, 0), 0, (0, 0), np.full(64, np.inf), (4.0, 0))
        self.assertTrue(math.isfinite(v) and math.isfinite(w))
        self.assertGreater(v, 0)
        self.assertLessEqual(v, planner.cfg.max_accel * planner.cfg.dt + 1e-6)
        self.assertLessEqual(abs(w), planner.cfg.max_dyaw_rate * planner.cfg.dt + 1e-6)


if __name__ == "__main__":
    unittest.main()
