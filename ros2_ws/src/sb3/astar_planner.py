# Research snapshot for off-road navigation, based on jackvice/RoboTerrain.
# Local project version; see UPSTREAM.md for attribution and changes.
"""
A* global path planner for rover navigation baseline.

Builds a 2D occupancy grid from accumulated lidar scans and runs A*
to produce waypoints that feed a local DWA planner.  All
computations are pure Python + numpy — no ROS dependencies.
"""

import math
import heapq
import xml.etree.ElementTree as ET
import numpy as np


# ---------------------------------------------------------------------------
# Occupancy Grid
# ---------------------------------------------------------------------------

class OccupancyGrid:
    """
    Probabilistic 2D occupancy grid, updated incrementally from lidar scans.

    Cell values:
        UNKNOWN  = -1
        FREE     = 0
        OCCUPIED = 100   (threshold at 50 for collision checks)

    By default the grid covers [-18, 18] m with 0.2 m resolution → 180×180.
    """

    UNKNOWN  = -1
    FREE     = 0
    OCCUPIED = 100

    def __init__(self, x_min=-18.0, x_max=18.0, y_min=-18.0, y_max=18.0,
                 resolution=0.2):
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.resolution = resolution

        w = int((x_max - x_min) / resolution) + 1
        h = int((y_max - y_min) / resolution) + 1
        self.width = w
        self.height = h
        self.grid = np.full((h, w), self.UNKNOWN, dtype=np.int8)

    # ---- coordinate helpers ------------------------------------------------

    def world_to_grid(self, wx, wy):
        """Return (gx, gy) or (None, None) when out of bounds."""
        gx = int((wx - self.x_min) / self.resolution)
        gy = int((wy - self.y_min) / self.resolution)
        if 0 <= gx < self.width and 0 <= gy < self.height:
            return gx, gy
        return None, None

    def grid_to_world(self, gx, gy):
        wx = (gx + 0.5) * self.resolution + self.x_min
        wy = (gy + 0.5) * self.resolution + self.y_min
        return wx, wy

    def in_bounds(self, gx, gy):
        return 0 <= gx < self.width and 0 <= gy < self.height

    def in_bounds_world(self, wx, wy):
        gx, gy = self.world_to_grid(wx, wy)
        return gx is not None

    def is_occupied(self, gx, gy):
        if not self.in_bounds(gx, gy):
            return True
        return self.grid[gy, gx] >= 50

    def is_free(self, gx, gy):
        if not self.in_bounds(gx, gy):
            return False
        return self.grid[gy, gx] == self.FREE

    def cell_center_world(self, gx, gy):
        """Return world coordinates of the cell centre."""
        wx = (gx + 0.5) * self.resolution + self.x_min
        wy = (gy + 0.5) * self.resolution + self.y_min
        return wx, wy

    # ---- static obstacle loading -------------------------------------------

    def load_static_world(self, world_name, world_file_path=None):
        """Mark environment boundaries. Parse explicit box/cylinder models
        from SDF if a world file path is given."""
        # Mark boundary walls as occupied (1-cell thick border)
        self.grid[0, :] = self.OCCUPIED
        self.grid[-1, :] = self.OCCUPIED
        self.grid[:, 0] = self.OCCUPIED
        self.grid[:, -1] = self.OCCUPIED

        if world_file_path is None:
            return

        try:
            tree = ET.parse(world_file_path)
            root = tree.getroot()
            self._parse_sdf_models(root)
        except (ET.ParseError, FileNotFoundError) as e:
            print(f"[OccupancyGrid] Could not parse world file: {e}")

    def _parse_sdf_models(self, root):
        """Walk <model> elements for box/cylinder obstacles."""
        for model in root.iter('model'):
            name = model.get('name', '')
            if name.startswith('inspection_geom') or name.startswith('sun'):
                continue
            if name == 'rover_zero4wd':
                continue

            model_pose = self._parse_pose(model.find('pose'))
            if model_pose is None:
                continue

            for link in model.iter('link'):
                for collision in link.iter('collision'):
                    geom = collision.find('geometry')
                    if geom is None:
                        continue
                    self._rasterize_geometry(geom, model_pose)

    def _parse_pose(self, elem):
        if elem is None or elem.text is None:
            return None
        parts = elem.text.strip().split()
        if len(parts) >= 2:
            return float(parts[0]), float(parts[1])
        return None

    def _rasterize_geometry(self, geom, model_pose):
        """Rasterize a <geometry> into grid cells. Supports <box> only."""
        box = geom.find('box')
        if box is None:
            return
        size_elem = box.find('size')
        if size_elem is None or size_elem.text is None:
            return
        parts = size_elem.text.strip().split()
        if len(parts) < 2:
            return
        hx = float(parts[0]) / 2.0
        hy = float(parts[1]) / 2.0

        cx, cy = model_pose
        x0 = cx - hx
        x1 = cx + hx
        y0 = cy - hy
        y1 = cy + hy

        gx0, gy0 = self.world_to_grid(x0, y0)
        gx1, gy1 = self.world_to_grid(x1, y1)
        if gx0 is None or gx1 is None:
            return
        gx0, gx1 = max(0, min(gx0, gx1)), min(self.width - 1, max(gx0, gx1))
        gy0, gy1 = max(0, min(gy0, gy1)), min(self.height - 1, max(gy0, gy1))
        self.grid[gy0:gy1 + 1, gx0:gx1 + 1] = self.OCCUPIED

    # ---- dynamic lidar update ----------------------------------------------

    def update_from_lidar(self, pose_xy, yaw, lidar_ranges, max_range=12.0):
        """
        Raycast from the current robot pose for each lidar beam.

        Cells along each ray → FREE; cell at end-point → OCCUPIED.
        Each ray uses Bresenham for efficiency and only touches each cell once.
        """
        n_beams = len(lidar_ranges)
        angles = np.linspace(-math.pi, math.pi, n_beams, endpoint=False) + yaw
        rx, ry = pose_xy[0], pose_xy[1]

        for i, r in enumerate(lidar_ranges):
            if not np.isfinite(r) or r >= max_range:
                continue
            theta = angles[i]
            ex = rx + r * math.cos(theta)
            ey = ry + r * math.sin(theta)
            self._raycast(rx, ry, ex, ey)

    def _raycast(self, x0, y0, x1, y1):
        """Bresenham raycast: mark free cells along the ray, occupied at
        the end point."""
        gx0, gy0 = self.world_to_grid(x0, y0)
        gx1, gy1 = self.world_to_grid(x1, y1)
        if gx0 is None or gx1 is None:
            return

        cells = _bresenham_line(gx0, gy0, gx1, gy1)
        if not cells:
            return

        # Mark all but last as FREE (probabilistic: incrementally increase
        # confidence)
        for gx, gy in cells[:-1]:
            if self.in_bounds(gx, gy):
                if self.grid[gy, gx] == self.UNKNOWN:
                    self.grid[gy, gx] = self.FREE
                elif self.grid[gy, gx] > self.FREE and self.grid[gy, gx] < self.OCCUPIED:
                    self.grid[gy, gx] = max(self.FREE, self.grid[gy, gx] - 5)

        # Mark last cell as OCCUPIED (single hit is trusted for sparse lidar)
        gx, gy = cells[-1]
        if self.in_bounds(gx, gy):
            self.grid[gy, gx] = self.OCCUPIED

    def inflate_obstacles(self, radius_m):
        """Inflate occupied cells by radius_m so the planner keeps a safety
        margin around obstacles.  Modifies self.grid in-place."""
        radius_cells = int(math.ceil(radius_m / self.resolution))
        if radius_cells < 1:
            return

        occupied_mask = self.grid >= 50
        if not np.any(occupied_mask):
            return

        inflated = np.copy(self.grid)
        occ_indices = np.argwhere(occupied_mask)
        r2 = radius_cells * radius_cells
        for gy, gx in occ_indices:
            for dy in range(-radius_cells, radius_cells + 1):
                for dx in range(-radius_cells, radius_cells + 1):
                    if dx * dx + dy * dy > r2:
                        continue
                    ny, nx = gy + dy, gx + dx
                    if self.in_bounds(nx, ny) and inflated[ny, nx] < 50:
                        inflated[ny, nx] = 50

        self.grid = inflated

    # ---- reset / query -----------------------------------------------------

    def reset(self):
        self.grid.fill(self.UNKNOWN)
        # Re-mark boundaries
        self.grid[0, :] = self.OCCUPIED
        self.grid[-1, :] = self.OCCUPIED
        self.grid[:, 0] = self.OCCUPIED
        self.grid[:, -1] = self.OCCUPIED


# ---------------------------------------------------------------------------
# Bresenham line
# ---------------------------------------------------------------------------

def _bresenham_line(x0, y0, x1, y1):
    """Yield all grid cells on a 2D line from (x0,y0) to (x1,y1) inclusive."""
    cells = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    cx, cy = x0, y0
    while True:
        cells.append((cx, cy))
        if cx == x1 and cy == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            cx += sx
        if e2 < dx:
            err += dx
            cy += sy

    return cells


# ---------------------------------------------------------------------------
# Path simplification
# ---------------------------------------------------------------------------

def simplify_path(waypoints, grid):
    """
    Remove redundant collinear waypoints and waypoints that have a clear
    line-of-sight to a later waypoint.
    """
    if len(waypoints) <= 2:
        return waypoints

    simplified = [waypoints[0]]
    i = 0
    while i < len(waypoints) - 1:
        # try to skip as many as possible while keeping los clear
        best = i + 1
        for j in range(len(waypoints) - 1, i, -1):
            if _has_los(waypoints[i], waypoints[j], grid):
                best = j
                break
        simplified.append(waypoints[best])
        i = best
    return simplified


def _has_los(p1, p2, grid):
    """Check line-of-sight between two world-coordinate points on the grid."""
    gx0, gy0 = grid.world_to_grid(p1[0], p1[1])
    gx1, gy1 = grid.world_to_grid(p2[0], p2[1])
    if gx0 is None or gx1 is None:
        return False
    for gx, gy in _bresenham_line(gx0, gy0, gx1, gy1):
        if grid.is_occupied(gx, gy):
            return False
    return True


# ---------------------------------------------------------------------------
# A* search
# ---------------------------------------------------------------------------

def astar_search(grid, start_wx, start_wy, goal_wx, goal_wy):
    """
    A* on the occupancy grid.

    Returns:
        List of (x, y) waypoints in world coordinates, or None when no path
        exists.
    """
    sx, sy = grid.world_to_grid(start_wx, start_wy)
    gx, gy = grid.world_to_grid(goal_wx, goal_wy)

    if sx is None or sy is None:
        return None

    # Snap goal into free space if occupied / unknown
    gx, gy = _snap_to_free(gx, gy, grid)

    if (sx, sy) == (gx, gy):
        return [(start_wx, start_wy), (goal_wx, goal_wy)]

    # 8-connected neighbours
    neighbours = [(-1, -1), (-1, 0), (-1, 1),
                  (0, -1),           (0, 1),
                  (1, -1),  (1, 0),  (1, 1)]

    open_set = [(0.0, 0, sx, sy)]  # (f, tiebreaker, gx, gy)
    came_from = {}
    g_score = {(sx, sy): 0.0}
    visited = 0

    while open_set:
        _, _, cx, cy = heapq.heappop(open_set)
        visited += 1

        if (cx, cy) == (gx, gy):
            path = _reconstruct_path(came_from, (sx, sy), (gx, gy), grid)
            # sort by visit count for diagnostics
            return simplify_path(path, grid)

        if visited > 50000:  # safety limit
            return None

        current_g = g_score[(cx, cy)]

        for dx, dy in neighbours:
            nx, ny = cx + dx, cy + dy
            if not grid.in_bounds(nx, ny):
                continue
            if grid.is_occupied(nx, ny):
                continue

            # Prevent diagonal squeezing between occupied cells
            if dx != 0 and dy != 0:
                if grid.is_occupied(cx + dx, cy) and grid.is_occupied(cx, cy + dy):
                    continue

            move_cost = 1.414 if dx != 0 and dy != 0 else 1.0
            new_g = current_g + move_cost

            if (nx, ny) not in g_score or new_g < g_score[(nx, ny)]:
                g_score[(nx, ny)] = new_g
                h = _heuristic(nx, ny, gx, gy)
                # Add a tiny tiebreaker proportional to distance for efficiency
                f = new_g + h + 0.001 * (new_g)
                heapq.heappush(open_set, (f, visited, nx, ny))
                came_from[(nx, ny)] = (cx, cy)

    return None


def _heuristic(gx, gy, goal_gx, goal_gy):
    return math.sqrt((gx - goal_gx) ** 2 + (gy - goal_gy) ** 2)


def _snap_to_free(gx, gy, grid, max_radius=15):
    """If (gx, gy) is occupied or unknown, find nearest free cell within
    radius (grid cells)."""
    if not grid.is_occupied(gx, gy):
        return gx, gy
    for r in range(1, max_radius + 1):
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                nx, ny = gx + dx, gy + dy
                if grid.in_bounds(nx, ny) and not grid.is_occupied(nx, ny):
                    return nx, ny
    return gx, gy


def _reconstruct_path(came_from, start, goal, grid):
    path = []
    current = goal
    while current != start:
        wx, wy = grid.cell_center_world(current[0], current[1])
        path.append((wx, wy))
        current = came_from.get(current)
        if current is None:
            return []
    wx, wy = grid.cell_center_world(start[0], start[1])
    path.append((wx, wy))
    path.reverse()
    return path
