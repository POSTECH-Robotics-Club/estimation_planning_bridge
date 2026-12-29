"""BR1 LocalGrid and independent high-level inflation. No robot I/O.

Coordinates: odom +x forward at yaw=0, +y left, rows=y, cols=x.
Inputs must already be time-aligned, transformed and classified. A single
LiDAR plane cannot authorize full-height free cells.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import os
import tempfile

import numpy as np
from scipy.ndimage import distance_transform_edt

UNKNOWN, FREE, OCCUPIED = -1, 0, 100
COLLISION, COST_UNKNOWN = 254, 255
LIDAR, DEPTH, FULL_HEIGHT_FREE, HISTORICAL = 1, 2, 4, 8


@dataclass(frozen=True)
class GridConfig:
    resolution: float = 0.02
    width: int = 200
    height: int = 200
    free_timeout_ms: int = 1000
    max_input_age_ms: int = 300

    def __post_init__(self):
        if not math.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("resolution must be positive")
        for name in ("width", "height", "free_timeout_ms", "max_input_age_ms"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class CostConfig:
    robot_length_m: float = 0.30
    robot_width_m: float = 0.30
    safety_margin_m: float = 0.05
    inflation_radius_m: float = 0.50
    decay_per_m: float = 8.0

    @property
    def collision_radius_m(self):
        return math.hypot(self.robot_length_m, self.robot_width_m) / 2 + self.safety_margin_m

    def __post_init__(self):
        vals = (self.robot_length_m, self.robot_width_m, self.safety_margin_m,
                self.inflation_radius_m, self.decay_per_m)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("nonfinite costmap parameter")
        if min(self.robot_length_m, self.robot_width_m, self.decay_per_m) <= 0 or self.safety_margin_m < 0:
            raise ValueError("invalid footprint, margin or decay")
        if self.inflation_radius_m <= self.collision_radius_m:
            raise ValueError("inflation radius must exceed collision radius")


def _xy(a):
    a = np.asarray(a, dtype=np.float64)
    if a.shape == (0,):
        a = a.reshape(0, 2)
    if a.ndim < 1 or a.shape[-1] != 2 or not np.isfinite(a).all():
        raise ValueError("finite XY coordinates required (..., 2)")
    return a


def xy_to_ij(xy, origin_x, origin_y, resolution):
    """Return column i, row j. Out-of-range indices are deliberately unclipped."""
    a = _xy(xy)
    ij = np.floor((a - [origin_x, origin_y]) / resolution).astype(np.int64)
    return ij[..., 0], ij[..., 1]


@dataclass(frozen=True)
class LocalGrid:
    stamp_ns: int
    sequence: int
    frame_epoch: int
    valid: bool
    clock: str
    resolution: float
    origin_x: float
    origin_y: float
    occupancy: np.ndarray
    age_ms: np.ndarray
    observation_mask: np.ndarray
    last_observation_ns: int | None

    @property
    def width(self):
        return self.occupancy.shape[1]

    @property
    def height(self):
        return self.occupancy.shape[0]

    @property
    def extent(self):
        return (self.origin_x, self.origin_x + self.width * self.resolution,
                self.origin_y, self.origin_y + self.height * self.resolution)

    def header(self):
        return dict(schema_version=1, stamp_ns=self.stamp_ns, sequence=self.sequence,
                    frame_id="odom", frame_epoch=self.frame_epoch, valid=self.valid,
                    clock=self.clock, resolution=self.resolution, width=self.width,
                    height=self.height, origin_x=self.origin_x, origin_y=self.origin_y,
                    origin_yaw=0.0)

    def __post_init__(self):
        if self.occupancy.ndim != 2 or not all(self.occupancy.shape):
            raise ValueError("invalid grid shape")
        for a, dtype in ((self.occupancy, np.int8), (self.age_ms, np.uint16),
                         (self.observation_mask, np.uint8)):
            if a.shape != self.occupancy.shape or a.dtype != dtype or not a.flags.c_contiguous:
                raise ValueError("incorrect layer shape, dtype or layout")
        if not np.isin(self.occupancy, [-1, 0, 100]).all():
            raise ValueError("unexpected occupancy code")
        if (not all(math.isfinite(v) for v in (self.origin_x, self.origin_y, self.resolution))
                or self.resolution <= 0):
            raise ValueError("invalid origin or resolution")
        if not self.clock or min(self.stamp_ns, self.sequence, self.frame_epoch) < 0:
            raise ValueError("invalid header")
        if self.last_observation_ns is not None and not 0 <= self.last_observation_ns <= self.stamp_ns:
            raise ValueError("invalid observation time")
        for a in (self.occupancy, self.age_ms, self.observation_mask):
            a.setflags(write=False)


class RollingGrid:
    """Integer-cell odom-aligned grid. Occupancy and observation time roll together.

    Call move_center(x,y), then observe_xy() with a synchronized batch. The
    caller owns clock alignment, pose validity, classification and sensor health.
    Observations use the same clock/epoch as snapshots. Epoch changes require reset.
    """
    def __init__(self, config=GridConfig(), *, frame_epoch=0, clock="costmap_sim"):
        self.config = config
        self.reset(frame_epoch, clock=clock)

    def reset(self, frame_epoch, *, clock=None, center=(0.0, 0.0)):
        if type(frame_epoch) is not int or not 0 <= frame_epoch < 2**32:
            raise ValueError("frame_epoch must be uint32")
        self.frame_epoch = frame_epoch
        self.clock = clock if clock is not None else self.clock
        if not self.clock:
            raise ValueError("clock required")
        self.sequence = 0
        self.last_observation_ns = None
        self.last_snapshot_ns = None
        self.origin_i, self.origin_j = self._center_indices(*center)
        shape = (self.config.height, self.config.width)
        self.occupancy = np.full(shape, UNKNOWN, dtype=np.int8)
        self.observed_ns = np.full(shape, -1, dtype=np.int64)
        self.mask = np.zeros(shape, dtype=np.uint8)

    def _center_indices(self, x, y):
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("nonfinite robot center")
        c = self.config
        return (math.floor(x / c.resolution) - c.width // 2,
                math.floor(y / c.resolution) - c.height // 2)

    @property
    def origin_x(self):
        return self.origin_i * self.config.resolution

    @property
    def origin_y(self):
        return self.origin_j * self.config.resolution

    def move_center(self, x, y):
        ni, nj = self._center_indices(x, y)
        dx, dy = ni - self.origin_i, nj - self.origin_j
        if not (dx or dy):
            return
        h, w = self.occupancy.shape
        for name, fill in (("occupancy", UNKNOWN), ("observed_ns", -1), ("mask", 0)):
            a = getattr(self, name)
            moved = np.full_like(a, fill)
            if abs(dx) < w and abs(dy) < h:
                sx, ex = max(0, dx), min(w, w + dx)
                sy, ey = max(0, dy), min(h, h + dy)
                moved[sy-dy:ey-dy, sx-dx:ex-dx] = a[sy:ey, sx:ex]
            setattr(self, name, moved)
        self.origin_i, self.origin_j = ni, nj

    def _indices(self, points):
        points = _xy(points).reshape(-1, 2)
        i, j = xy_to_ij(points, self.origin_x, self.origin_y, self.config.resolution)
        ok = (i >= 0) & (i < self.config.width) & (j >= 0) & (j < self.config.height)
        return j[ok], i[ok]

    def observe_xy(self, stamp_ns, *, occupied_xy=(), free_xy=(),
                   occupied_source=0, free_source=0, full_height_free=False,
                   frame_epoch=None, clock=None):
        """Fuse one batch. Source bits 1=LiDAR, 2=Depth, 0=synthetic/unspecified.

        free_xy is ignored unless the caller certifies full-height free evidence.
        Occupied wins over free within this batch and across batches at the same
        timestamp. Later certified free observations may clear prior occupancy.
        A source that cannot prove clearing must pass full_height_free=False.
        """
        if type(stamp_ns) is not int or not 0 <= stamp_ns <= np.iinfo(np.int64).max:
            raise ValueError("nonnegative integer timestamp required")
        if frame_epoch is not None and frame_epoch != self.frame_epoch:
            raise ValueError("wrong frame epoch")
        if clock is not None and clock != self.clock:
            raise ValueError("wrong clock")
        if self.last_observation_ns is not None and stamp_ns < self.last_observation_ns:
            raise ValueError("out-of-order observation")
        if self.last_snapshot_ns is not None and stamp_ns < self.last_snapshot_ns:
            raise ValueError("observation older than already-published snapshot")
        if occupied_source not in (0, 1, 2, 3) or free_source not in (0, 1, 2, 3):
            raise ValueError("source bits must be LiDAR/Depth only")

        oj, oi = self._indices(occupied_xy)
        fj, fi = self._indices(free_xy)
        if full_height_free:
            old_hit = (self.occupancy[fj, fi] == OCCUPIED) & (self.observed_ns[fj, fi] == stamp_ns)
            fj, fi = fj[~old_hit], fi[~old_hit]
            self.occupancy[fj, fi] = FREE
            self.observed_ns[fj, fi] = stamp_ns
            self.mask[fj, fi] = free_source | FULL_HEIGHT_FREE
        previous = (self.occupancy[oj, oi] == OCCUPIED) & (self.observed_ns[oj, oi] == stamp_ns)
        bits = np.where(previous, self.mask[oj, oi] | occupied_source, occupied_source).astype(np.uint8)
        self.occupancy[oj, oi] = OCCUPIED
        self.observed_ns[oj, oi] = stamp_ns
        self.mask[oj, oi] = bits
        self.last_observation_ns = stamp_ns

    def snapshot(self, stamp_ns, *, input_valid=True):
        if type(stamp_ns) is not int or not 0 <= stamp_ns <= np.iinfo(np.int64).max:
            raise ValueError("nonnegative integer timestamp required")
        if ((self.last_snapshot_ns is not None and stamp_ns < self.last_snapshot_ns)
                or (self.last_observation_ns is not None and stamp_ns < self.last_observation_ns)):
            raise ValueError("snapshot timestamp runs backwards")
        age = stamp_ns - np.maximum(self.observed_ns, 0)
        expired = (self.occupancy == FREE) & (age > self.config.free_timeout_ms * 1_000_000)
        self.occupancy[expired] = UNKNOWN
        self.observed_ns[expired] = -1
        self.mask[expired] = 0
        observed = self.observed_ns >= 0
        ages = np.full(self.occupancy.shape, 65535, dtype=np.uint16)
        ms = age // 1_000_000
        representable = observed & (ms <= 65534)
        ages[representable] = ms[representable].astype(np.uint16)
        masks = self.mask.copy()
        if self.last_observation_ns is not None:
            masks[observed & (self.observed_ns < self.last_observation_ns)] |= HISTORICAL
        valid = bool(input_valid and self.last_observation_ns is not None
                     and stamp_ns - self.last_observation_ns <= self.config.max_input_age_ms * 1_000_000)
        grid = LocalGrid(stamp_ns, self.sequence, self.frame_epoch, valid, self.clock,
                         self.config.resolution, self.origin_x, self.origin_y,
                         self.occupancy.copy(), ages, masks, self.last_observation_ns)
        self.sequence += 1
        self.last_snapshot_ns = stamp_ns
        return grid


@dataclass(frozen=True)
class Costmap:
    grid: LocalGrid
    config: CostConfig
    cost: np.ndarray
    distance_m: np.ndarray
    clearance_m: np.ndarray
    query_radius_m: float

    def lookup(self, xy, *, block_unknown_footprint=True):
        """World XY -> uint8 cost. Outside/invalid -> 255, blocked footprint -> 254.

        Default rejects poses whose circular footprint overlaps unknown space.
        clearance_m includes occupied, unknown and the outside boundary.
        """
        i, j = xy_to_ij(xy, self.grid.origin_x, self.grid.origin_y, self.grid.resolution)
        out = np.full(np.shape(i), COST_UNKNOWN, dtype=np.uint8)
        inside = (i >= 0) & (i < self.grid.width) & (j >= 0) & (j < self.grid.height)
        if self.grid.valid:
            y, x = j[inside], i[inside]
            val = self.cost[y, x].copy()
            if block_unknown_footprint:
                blocked = (val != COST_UNKNOWN) & (self.clearance_m[y, x] <= self.query_radius_m)
                val[blocked] = COLLISION
            out[inside] = val
        return out


def build_costmap(grid, config=CostConfig()):
    """High-level layer derived from raw occupancy without altering it.

    EDT measures cell-center distances. Include two half-cell diagonals
    conservatively for obstacle extent and arbitrary query position in a cell.
    """
    occ = grid.occupancy
    r = grid.resolution
    occupied = occ == OCCUPIED
    distance = (distance_transform_edt(~occupied, sampling=r) if occupied.any()
                else np.full(occ.shape, np.inf))
    query_radius = config.collision_radius_m + math.sqrt(2) * r
    # d below is a conservative lower bound on physical clearance.
    d = np.maximum(distance - math.sqrt(2)*r, 0)
    cost = np.zeros(occ.shape, dtype=np.uint8)
    band = (d > config.collision_radius_m) & (d < config.inflation_radius_m)
    cost[band] = np.clip(np.ceil(253 * np.exp(-config.decay_per_m *
                   (d[band] - config.collision_radius_m))), 1, 253).astype(np.uint8)
    cost[d <= config.collision_radius_m] = COLLISION
    cost[occ == UNKNOWN] = COST_UNKNOWN
    if not grid.valid:
        cost.fill(COST_UNKNOWN)
    # Padded one-cell blocked border represents unknown space beyond grid.
    clearance = distance_transform_edt(np.pad(occ == FREE, 1, constant_values=False),
                                        sampling=r)[1:-1, 1:-1].copy()
    return Costmap(grid, config, cost, distance.astype(np.float32),
                   clearance.astype(np.float32), query_radius)


def save_snapshot(path, costmap, *, metadata=None):
    """Atomic offline exchange; one NPZ holds matching header and layers."""
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("snapshot filename must end with .npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    g = costmap.grid
    from dataclasses import asdict
    summary = dict(cost_config=asdict(costmap.config),
                   collision_radius_m=costmap.config.collision_radius_m,
                   query_radius_m=costmap.query_radius_m,
                   last_observation_ns=g.last_observation_ns,
                   source_metadata=metadata or {})
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
            temp = Path(f.name)
            np.savez_compressed(f, **g.header(), occupancy=g.occupancy, age_ms=g.age_ms,
                                observation_mask=g.observation_mask, costmap=costmap.cost,
                                distance_m=costmap.distance_m, clearance_m=costmap.clearance_m,
                                metadata_json=json.dumps(summary, ensure_ascii=False, allow_nan=False))
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()
    return path


def load_snapshot(path):
    """Load LocalGrid only; regenerate inflation locally with build_costmap."""
    with np.load(path, allow_pickle=False) as f:
        if (int(f["schema_version"]) != 1 or str(f["frame_id"]) != "odom"
                or float(f["origin_yaw"]) != 0):
            raise ValueError("incompatible LocalGrid schema/frame")
        g = LocalGrid(int(f["stamp_ns"]), int(f["sequence"]), int(f["frame_epoch"]),
                      bool(f["valid"]), str(f["clock"]), float(f["resolution"]),
                      float(f["origin_x"]), float(f["origin_y"]),
                      f["occupancy"], f["age_ms"], f["observation_mask"],
                      json.loads(str(f["metadata_json"]))["last_observation_ns"])
        if g.width != int(f["width"]) or g.height != int(f["height"]):
            raise ValueError("header shape mismatch")
    return g
