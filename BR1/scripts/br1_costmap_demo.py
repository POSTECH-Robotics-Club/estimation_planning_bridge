"""Offline BR1 costmap demonstration. Never opens serial, CAN or network ports."""
import argparse
from dataclasses import replace
from pathlib import Path
import math
import time

import numpy as np
import yaml

from br1_costmap import (GridConfig, CostConfig, RollingGrid, build_costmap,
                         save_snapshot, COLLISION, COST_UNKNOWN)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "costmap.yaml"


class World:
    """Synthetic ground truth: a planar room and axis-aligned boxes.

    The virtual sensor can certify the entire collision-relevant height range
    along visible rays by construction. This is idealized, not a YDLIDAR model.
    """
    def __init__(self, resolution, rays, max_range):
        self.resolution = resolution
        self.span = int(math.ceil(4.0 / resolution))
        self.origin = -self.span * resolution
        self.size = 2 * self.span
        self.max_range = max_range
        axis = self.origin + (np.arange(self.size) + .5) * resolution
        x, y = np.meshgrid(axis, axis)
        boxes = [
            (-2.30, -2.24, -2.0, 2.0), (2.34, 2.40, -2.0, 2.0),
            (-2.3, 2.4, -2.0, -1.94), (-2.3, 2.4, 1.94, 2.0),
            (0.98, 1.30, -0.55, 0.38), (-1.30, -0.95, 0.55, 1.25),
            (-0.50, 0.15, -1.30, -1.03), (0.42, 0.82, 0.96, 1.25),
        ]
        # Mark all cells whose area intersects a rectangle.
        r = resolution / 2
        self.truth = np.zeros((self.size, self.size), dtype=bool)
        for xmin, xmax, ymin, ymax in boxes:
            self.truth |= ((x+r > xmin) & (x-r < xmax) & (y+r > ymin) & (y-r < ymax))
        self.angles = np.arange(rays) * (2*math.pi/rays)
        self.steps = np.linspace(0, max_range, int(math.ceil(max_range / (resolution/2)))+1)

    @property
    def extent(self):
        end = self.origin + self.size * self.resolution
        return self.origin, end, self.origin, end

    def scan(self, x, y, yaw):
        # Approximate grid traversal at no more than half-cell intervals.
        # All free cells are sampled in front of the first occupied sample.
        a = self.angles + yaw
        wx = x + np.cos(a)[:, None] * self.steps[None, :]
        wy = y + np.sin(a)[:, None] * self.steps[None, :]
        i = np.floor((wx-self.origin)/self.resolution).astype(np.int32)
        j = np.floor((wy-self.origin)/self.resolution).astype(np.int32)
        inside = (i >= 0) & (i < self.size) & (j >= 0) & (j < self.size)
        ii, jj = np.clip(i, 0, self.size-1), np.clip(j, 0, self.size-1)
        hits = inside & self.truth[jj, ii]
        stopped = hits | ~inside
        first = np.where(stopped.any(axis=1), stopped.argmax(axis=1), len(self.steps))
        free = (np.arange(len(self.steps))[None, :] < first[:, None]) & inside & ~hits
        ray = np.arange(len(a))
        idx = np.minimum(first, len(self.steps)-1)
        hit_mask = (first < len(self.steps)) & hits[ray, idx]
        free_flat = np.unique(jj[free].astype(np.int64)*self.size + ii[free])
        hit_flat = np.unique(jj[ray[hit_mask], idx[hit_mask]].astype(np.int64)*self.size
                             + ii[ray[hit_mask], idx[hit_mask]])
        def centers(flat):
            return self.origin + (np.column_stack((flat % self.size, flat // self.size))+.5)*self.resolution
        return centers(free_flat), centers(hit_flat), np.column_stack((wx[ray, idx], wy[ray, idx]))


class Simulation:
    def __init__(self, grid_config, cost_config, settings):
        self.grid_config = grid_config
        self.cost_config = cost_config
        self.hz = int(settings["update_hz"])
        rays = int(settings["scan_rays"])
        self.max_range = float(settings["scan_range_m"])
        self.speed = float(settings["linear_speed_m_s"])
        self.turn = float(settings["angular_speed_rad_s"])
        if (not np.isfinite([self.max_range, self.speed, self.turn]).all() or
                self.hz <= 0 or rays < 8 or min(self.max_range, self.speed, self.turn) <= 0):
            raise ValueError("invalid simulation settings")
        self.dt = 1 / self.hz
        self.world = World(grid_config.resolution, rays, self.max_range)
        self.epoch = -1
        self.reset()

    def reset(self):
        self.epoch += 1
        self.grid = RollingGrid(self.grid_config, frame_epoch=self.epoch)
        self.tick = 0
        self.x = self.y = self.yaw = 0.
        self.v = self.omega = 0.
        self.command = "STOP"
        self.status = "READY"
        self.path = [(0., 0.)]
        self.sense()

    def sense(self):
        start = time.perf_counter()
        stamp = round(self.tick * 1e9 / self.hz)
        self.grid.move_center(self.x, self.y)
        free, hit, self.endpoints = self.world.scan(self.x, self.y, self.yaw)
        self.grid.observe_xy(stamp, free_xy=free, occupied_xy=hit, full_height_free=True)
        self.snapshot = self.grid.snapshot(stamp)
        self.costmap = build_costmap(self.snapshot, self.cost_config)
        self.compute_ms = (time.perf_counter()-start)*1000

    def change_cost(self, config):
        self.cost_config = config
        self.costmap = build_costmap(self.snapshot, self.cost_config)

    def step(self):
        self.v = self.omega = 0.
        self.status = "READY" if self.command == "STOP" else self.command
        if self.command in ("W", "S"):
            v = self.speed if self.command == "W" else -self.speed
            dx = v*self.dt*math.cos(self.yaw)
            dy = v*self.dt*math.sin(self.yaw)
            # Check along the whole step, at no more than half a cell intervals.
            n = max(1, math.ceil(abs(v)*self.dt/(self.grid_config.resolution/2)))
            q = np.array([self.x, self.y]) + np.linspace(0, 1, n+1)[:, None]*[dx, dy]
            costs = self.costmap.lookup(q)
            if np.any(costs >= COLLISION):
                self.status = "BLOCKED (obstacle / unknown)"
                self.command = "STOP"
            else:
                self.x += dx
                self.y += dy
                self.v = v
        elif self.command in ("A", "D"):
            # Circular footprint: rotating in place cannot enlarge it in this demo.
            if int(self.costmap.lookup([self.x, self.y])) >= COLLISION:
                self.status = "BLOCKED (obstacle / unknown)"
                self.command = "STOP"
            else:
                self.omega = self.turn if self.command == "A" else -self.turn
                self.yaw = math.atan2(math.sin(self.yaw+self.omega*self.dt),
                                      math.cos(self.yaw+self.omega*self.dt))
        self.path.append((self.x, self.y))
        self.tick += 1
        self.sense()

    def export(self, output):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        meta = dict(source="synthetic_full_height_raycast", physical_robot=False,
                    robot_state=dict(x=self.x, y=self.y, yaw=self.yaw, v=self.v, omega=self.omega),
                    perception_health=dict(stamp_ns=self.snapshot.stamp_ns,
                                           frame_epoch=self.epoch, valid=self.snapshot.valid,
                                           lidar_valid=False, depth_valid=False,
                                           pose_transform_valid=True, tracking_valid=False,
                                           simulated_scan_valid=True, error_code=0),
                    frame_note="simulated pose and synthetic full-height evidence; no physical sensor timestamps",
                    dynamic_tracks_supported=False)
        p = save_snapshot(output / "local_grid_costmap.npz", self.costmap, metadata=meta)
        import json
        report = dict(local_grid=self.snapshot.header(), metadata=meta,
                      occupancy_values={str(k): int(np.count_nonzero(self.snapshot.occupancy==k))
                                        for k in (-1, 0, 100)},
                      costmap=dict(collision_radius_m=self.cost_config.collision_radius_m,
                                   inflation_radius_m=self.cost_config.inflation_radius_m,
                                   query_radius_m=self.costmap.query_radius_m),
                      last_compute_ms=self.compute_ms)
        (output/"metadata.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
        print(f"Saved {p}")
        return p


def make_figure(sim, output, *, interactive=True):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm, LinearSegmentedColormap
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle, Rectangle
    from matplotlib.transforms import Affine2D
    from matplotlib.widgets import Button, Slider

    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a5b4c4", "axes.labelcolor": "#475569",
                         "xtick.color": "#475569", "ytick.color": "#475569"})
    fig, axs = plt.subplots(1, 3, figsize=(14.4, 6.0), facecolor="#f4f7fb")
    fig.subplots_adjust(left=.055, right=.965, bottom=.33 if interactive else .24,
                        top=.79, wspace=.26)
    fig.text(.055,.955,"BR1  /  COSTMAP LAB", fontsize=21, weight="bold", color="#14263b")
    fig.text(.055,.91,"OFFLINE SIMULATION   •   ODOM FRAME   •   IDEALIZED FULL-HEIGHT SCAN",
             fontsize=9, color="#52667d", weight="medium")
    summary = fig.text(.055,.855,"",fontsize=10,color="#14263b", family="monospace")
    status = fig.text(.055,.105 if interactive else .06,"",fontsize=10, color="#165e83")
    for ax, title in zip(axs, ["Virtual environment", "Raw LocalGrid", "Inflated Costmap"]):
        ax.set_title(title, loc="left", weight="bold", pad=10, color="#172f44")
        ax.set_xlabel("odom x (m)")
        ax.set_ylabel("odom y (m)")
        ax.set_aspect("equal")
    occ_cmap = ListedColormap(["#aab4c3", "#ffffff", "#1c2734"])
    occ_norm = BoundaryNorm([-1.5, -.5, 50, 100.5], 3)
    # 0 free, 1..253 gradient, 254 lethal, 255 unknown.
    base = LinearSegmentedColormap.from_list("risk", ["#ffffff", "#fff2bd", "#fbb34f", "#ec663b"])
    cost_colors = np.vstack((base(np.linspace(0,1,254)),
                             np.array([[.68,.12,.16,1],[.67,.71,.77,1]])))
    cost_cmap = ListedColormap(cost_colors)
    world_im = axs[0].imshow(sim.world.truth, origin="lower", extent=sim.world.extent,
                          cmap=ListedColormap(["#ffffff","#1c2734"]), vmin=0, vmax=1,
                          interpolation="nearest")
    occ_im = axs[1].imshow(sim.snapshot.occupancy, origin="lower", extent=sim.snapshot.extent,
                           cmap=occ_cmap, norm=occ_norm, interpolation="nearest")
    cost_im = axs[2].imshow(sim.costmap.cost, origin="lower", extent=sim.snapshot.extent,
                            cmap=cost_cmap, vmin=-.5, vmax=255.5, interpolation="nearest")
    scan_lines = LineCollection([], colors="#33a8b6", linewidths=.45, alpha=.28)
    axs[0].add_collection(scan_lines)
    endpoints, = axs[0].plot([], [], ".", ms=1.2, color="#008897", alpha=.85)
    box = Rectangle((0,0),1,1, fill=False, edgecolor="#2876b7", linestyle="--", linewidth=1.1)
    axs[0].add_patch(box)
    bodies, circles, arrows, paths = [], [], [], []
    for ax in axs:
        body = Rectangle((-sim.cost_config.robot_length_m/2, -sim.cost_config.robot_width_m/2),
                         sim.cost_config.robot_length_m, sim.cost_config.robot_width_m,
                         fc="#1e65b5", ec="#164d88", linewidth=1.1, zorder=6)
        circle = Circle((0,0), sim.cost_config.collision_radius_m, fc="none",
                        ec="#1e65b5", ls="--", lw=1.2, zorder=5)
        ax.add_patch(body)
        ax.add_patch(circle)
        arrow, = ax.plot([], [], color="#ffffff", lw=2.1, zorder=7)
        path, = ax.plot([], [], color="#2876b7", lw=1.15, alpha=.8, zorder=4)
        bodies.append(body); circles.append(circle); arrows.append(arrow); paths.append(path)
    # Explicit legend avoids implying that unknown is a high numeric risk score.
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#aab4c3", label="Unknown"),
               Patch(facecolor="#fff", edgecolor="#aab4c3", label="Free"),
               Patch(facecolor="#1c2734", label="Occupied"),
               Patch(facecolor="#fbb34f", label="Inflation"),
               Patch(facecolor="#ad1f29", label="Collision zone"),
               Patch(facecolor="#1e65b5", label="BR1 + safety circle")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.155 if interactive else .105),
               ncol=6, frameon=False, fontsize=9)

    def refresh():
        g, c = sim.snapshot, sim.costmap
        occ_im.set_data(g.occupancy); occ_im.set_extent(g.extent)
        cost_im.set_data(c.cost); cost_im.set_extent(g.extent)
        for ax in axs[1:]:
            ax.set_xlim(g.extent[:2]); ax.set_ylim(g.extent[2:])
        axs[0].set_xlim(-2.5,2.5); axs[0].set_ylim(-2.2,2.2)
        box.set_bounds(g.origin_x,g.origin_y,g.width*g.resolution,g.height*g.resolution)
        p = np.array([sim.x, sim.y])
        ep = sim.endpoints[::12]
        scan_lines.set_segments(np.stack((np.broadcast_to(p,ep.shape),ep), axis=1))
        endpoints.set_data(sim.endpoints[:,0],sim.endpoints[:,1])
        pth = np.asarray(sim.path)
        for ax, body, circle, arrow, path in zip(axs,bodies,circles,arrows,paths):
            body.set_transform(Affine2D().rotate(sim.yaw).translate(*p)+ax.transData)
            circle.center = p; circle.radius = c.config.collision_radius_m
            fwd = p+.11*np.array([math.cos(sim.yaw),math.sin(sim.yaw)])
            arrow.set_data([p[0],fwd[0]],[p[1],fwd[1]])
            path.set_data(pth[:,0],pth[:,1])
        known = 100 * np.mean(g.occupancy != -1)
        summary.set_text(f"x {sim.x:+.3f} m   y {sim.y:+.3f} m   yaw {sim.yaw:+.3f} rad"
                         f"   v {sim.v:+.3f} m/s   w {sim.omega:+.3f} rad/s"
                         f"   known {known:.1f}%   step {sim.compute_ms:.1f} ms")
        status.set_text(f"{sim.status}  |  frame {g.sequence:04d}  |  {g.width} x {g.height} / {g.resolution:.2f} m"
                        f"  |  radius {c.config.collision_radius_m:.3f} m  |  origin ({g.origin_x:+.2f}, {g.origin_y:+.2f}) m")
        status.set_color("#ad1f29" if sim.status.startswith("BLOCKED") else "#165e83")

    if interactive:
        # Remove Matplotlib key bindings (s=save, r=home, etc.) for WASD controls.
        manager = fig.canvas.manager
        if manager is not None and getattr(manager, "key_press_handler_id", None):
            fig.canvas.mpl_disconnect(manager.key_press_handler_id)
        fig.text(.055,.04,"W/S move   A/D rotate   Space/Esc stop   R reset   E export   Q quit",
                 color="#52667d", fontsize=9)
        infl = Slider(fig.add_axes([.16,.235,.26,.018]),"Inflation (m)",
                      sim.cost_config.collision_radius_m + .005, max(.8,sim.cost_config.inflation_radius_m),
                      valinit=sim.cost_config.inflation_radius_m,valstep=.005,color="#1e65b5")
        margin = Slider(fig.add_axes([.60,.235,.23,.018]),"Margin (m)",0,
                        max(.15,sim.cost_config.safety_margin_m),valinit=sim.cost_config.safety_margin_m,
                        valstep=.005,color="#1e65b5")
        def tune(_):
            c = replace(sim.cost_config, safety_margin_m=float(margin.val),
                        inflation_radius_m=max(float(infl.val),
                          math.hypot(sim.cost_config.robot_length_m,sim.cost_config.robot_width_m)/2
                          + float(margin.val)+.005))
            sim.change_cost(c)
            if abs(infl.val-c.inflation_radius_m)>1e-8:
                infl.set_val(c.inflation_radius_m)
            refresh()
            fig.canvas.draw_idle()
        infl.on_changed(tune); margin.on_changed(tune)
        export_button = Button(fig.add_axes([.855,.025,.11,.044]),"Export NPZ",color="#e1eaf4",
                               hovercolor="#ccdff2")
        def export():
            sim.export(output)
            fig.savefig(Path(output)/"costmap_preview.png",dpi=150)
        export_button.on_clicked(lambda _: export())
        def on_key(event):
            key = (event.key or "").lower()
            if key in ("w","a","s","d"):
                sim.command = key.upper()
            elif key in (" ","space","escape"):
                sim.command = "STOP"
            elif key == "r":
                sim.reset()
            elif key == "e":
                export()
            elif key == "q":
                plt.close(fig)
        fig.canvas.mpl_connect("key_press_event",on_key)
        # Keep widget objects alive as long as the figure.
        fig._br1_widgets = (infl, margin, export_button)

    refresh()
    return fig, refresh


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    p.add_argument("--headless",action="store_true",help="run scripted demo without a GUI")
    p.add_argument("--steps",type=int,default=60,help="headless steps")
    p.add_argument("--speed",type=float,help="simulation-only m/s override")
    p.add_argument("--output",type=Path,default=ROOT/"runs"/"costmap_demo")
    args = p.parse_args()
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.speed is not None:
        settings["simulation"]["linear_speed_m_s"] = args.speed
    if args.steps < 1:
        p.error("--steps must be positive")
    if args.headless:
        import matplotlib
        matplotlib.use("Agg")
    sim = Simulation(GridConfig(**settings["grid"]),CostConfig(**settings["costmap"]),
                     settings["simulation"])
    import matplotlib.pyplot as plt
    if args.headless:
        durations = [int(args.steps*.48), int(args.steps*.67), int(args.steps*.94)]
        for k in range(args.steps):
            if k < durations[0]: cmd = "W"
            elif k < durations[1]: cmd = "A"
            elif k < durations[2]: cmd = "W"
            else: cmd = "STOP"
            if k == 0 or k in durations:
                sim.command = cmd
            sim.step()
        sim.export(args.output)
        fig, _ = make_figure(sim,args.output,interactive=False)
        fig.savefig(args.output/"costmap_preview.png",dpi=160)
        plt.close(fig)
        print(f"Frames: {sim.tick+1} | x={sim.x:.3f}, y={sim.y:.3f}, yaw={sim.yaw:.3f}")
        return
    fig, refresh = make_figure(sim,args.output)
    from matplotlib.animation import FuncAnimation
    def animate(_):
        sim.step()
        refresh()
    # No cache; update interval is a target, not a measured guaranteed frequency.
    anim = FuncAnimation(fig,animate,init_func=refresh,interval=1000/sim.hz,
                         blit=False,cache_frame_data=False)
    plt.show()
    # Hold animation reference through plt.show().
    return anim


if __name__ == "__main__":
    main()
