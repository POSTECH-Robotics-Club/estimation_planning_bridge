import numpy as np

from scipy.ndimage import distance_transform_edt

ROBOT_LENGTH = 0.30
ROBOT_WIDTH = 0.30
MARGIN = 0.05
INFLATION_RADIUS = 0.3
DECAY = 8.0

COLLISION_RADIUS = (
    np.hypot(ROBOT_LENGTH / 2, ROBOT_WIDTH / 2)
    + MARGIN
)

if not np.isfinite(INFLATION_RADIUS) or INFLATION_RADIUS <= COLLISION_RADIUS:
    raise ValueError("INFLATION_RADIUS must exceed COLLISION_RADIUS")


def build_costmap(occupancy, resolution=0.02):

    occupancy = np.asarray(occupancy)

    if occupancy.ndim != 2:
        raise ValueError("Expected 2D occupancy grid")

    if not np.isin(occupancy, [-1, 0, 100]).all():
        raise ValueError("Invalid occupancy values")

    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Invalid resolution")

    occupied = occupancy == 100
    unknown = occupancy == -1

    if occupied.any():
        distance = distance_transform_edt(
            ~occupied,
            sampling=resolution
        ).astype(np.float32)

        # Conservative correction for obstacle cell area
        distance = np.maximum(
            distance - resolution / np.sqrt(2), 0
        )
    else:
        distance = np.full(
            occupancy.shape,
            np.inf,
            dtype=np.float32
        )

    cost = np.zeros(
        occupancy.shape,
        dtype=np.uint8
    )

    inflated = (
        (distance > COLLISION_RADIUS) &
        (distance <= INFLATION_RADIUS)
    )

    cost[inflated] = np.rint(
        252 * np.exp(
            -DECAY *
            (distance[inflated] - COLLISION_RADIUS)
        )
    ).astype(np.uint8)

    cost[distance <= COLLISION_RADIUS] = 253
    cost[occupied] = 254

    # Preserve unknown cells in the planning costmap
    planning_cost = cost.copy()
    planning_cost[unknown] = 255

    return {
        "distance_field": distance,
        "obstacle_cost": cost,
        "planning_cost": planning_cost,
        "unknown_mask": unknown,
    }
