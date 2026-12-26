# PRC State Estimation Worlds

A collection of Gazebo and MuJoCo worlds, simulation assets, and helper scripts used by the PRC State Estimation team for robot simulation and controller testing.

The package contains modified files from the original project. It is intended to provide a shared set of environments for testing robot behavior under different terrain, friction, obstacle, and disturbance conditions.

## Contents

```text
Prc_state_Estimation_worlds/
├── compose.yaml
├── scripts/
├── simulation/
└── worlds/
```

## Installation / File Placement

Copy the files in each folder to the corresponding location in the `State_estimation` project.

| Package folder | Target location |
|---|---|
| `scripts/` | `~/State_estimation/scripts/` |
| `worlds/` | `~/State_estimation/worlds/` |
| `compose.yaml` | `~/State_estimation/compose.yaml` |
| `simulation/` | `~/State_estimation/src/simulation/` |

Some SDF files are not automatically reflected by the runtime environment. After adding or modifying an SDF world, copy it directly into the project's `worlds/` directory before running the simulation.

---

# Worlds

The repository contains Gazebo SDF worlds and MuJoCo XML scenes. The following descriptions are based on the included map files.

## Gazebo worlds (`worlds/`)

- **`high_friction_world.sdf`** — High-friction ground environment for evaluating robot behavior when wheel/ground traction is increased.
- **`slope_world.sdf`** — Sloped terrain for testing balancing and control performance on inclined ground.
- **`test_terrain.sdf`** — General terrain test environment for basic world and controller validation.
- **`wall_world.sdf`** — Environment containing walls or barrier structures for obstacle and collision testing.
- **`mud_world.sdf`** — Low-traction or mud-like surface environment for testing degraded wheel/ground interaction.
- **`ice_world.sdf`** — Very low-friction surface intended to emulate icy ground conditions.
- **`wind_world.sdf`** — Disturbance environment that applies wind effects to the robot.
- **`custom_world.sdf`** — Custom general-purpose environment for project-specific testing.
- **`bump_world.sdf`** — Uneven terrain with bump-like obstacles.
- **`scene_perlin_washboard.sdf`** — Randomized washboard-style terrain generated from Perlin-style obstacle parameters. Obstacle heights are varied randomly within a configured range.
- **`dynamic_obstacles.sdf`** — Environment containing moving obstacles.
- **`dynamic_wind_world.sdf`** — Environment for testing time-varying or dynamic wind disturbances.

## MuJoCo scenes (`simulation/`)

- **`scene.xml`** — Basic flat-ground scene used as a general baseline.
- **`scene_friction.xml`** — Surface-friction test scene.
- **`scene_ice.xml`** — Low-friction / ice-like surface scene.
- **`scene_mud.xml`** — Mud-like or reduced-traction scene.
- **`scene_slope.xml`** — Inclined terrain scene.
- **`scene_wall.xml`** — Scene with multiple walls for obstacle interaction testing.
- **`scene_bump.xml`** — Scene containing a grid or collection of bump obstacles.
- **`scene_sinusodial.xml`** — Uneven terrain formed with sinusoidal-style bump geometry.
- **`scene_perlin_washboard.xml`** — Washboard-style randomized obstacle terrain for MuJoCo.
- **`scene_dynamic_obstacles.xml`** — Scene with multiple dynamic obstacles managed during simulation.
- **`scene_wind.xml`** — Wind-disturbance test scene.
- **`scene_wind_dynamic.xml`** — Dynamic or time-varying wind test scene.
- **`scene_pit.xml`** — Pit-style terrain with separated floor and walkway structures.
- **`scene_maze.xml`** — Maze-like environment with outer boundaries and internal wall segments.

---

# Key Scripts and Utilities

## `scripts/generate_perlin_sdf.py`

Generates the `scene_perlin_washboard.sdf` world.

The script randomizes obstacle heights within a predefined range. Running it before a simulation produces a new terrain realization using newly generated random values.

This is useful when controller performance should be evaluated against multiple terrain variations rather than a single fixed obstacle layout.

## `scripts/world_generater.py`

A utility intended to convert YAML world descriptions into SDF/XML.

The current implementation requires revision and is **not currently recommended for use**.

## `simulation/balance_cad.urdf`

The robot CAD file has been renamed/replaced with `balance_cad.urdf`.

There is no modeling difference from the original CAD model. The purpose is to use a consistent CAD representation between Gazebo and MuJoCo.

## `simulation/generate_dynamic_world.py`

Used to generate moving-obstacle environments for MuJoCo.

Its role is to create obstacle definitions required by dynamic obstacle maps.

## `simulation/obstacle_controller.py`

Controls obstacle motion during simulation.

This Python module is used so that obstacles can move while the MuJoCo simulation is running rather than remaining static.

## `simulation/generate_perlin_map.py`

Generates randomized obstacle XML for MuJoCo.

It is used to create XML-based terrain or obstacle layouts with randomized geometry.

## `simulation/generate_gazebo_world.py`

Generates a Gazebo SDF world for moving-obstacle environments.

---

# Core Simulation: `simulate_robot.py`

`simulation/simulate_robot.py` is the main simulation entry point and the most important file in this package.

It is responsible for loading a selected MuJoCo world, running the robot simulation loop, applying the control logic, and integrating environment-specific behavior such as dynamic obstacles.

## Main responsibilities

### 1. Select and load a MuJoCo map

The script defines a `map_filename` variable that determines which MuJoCo XML scene is loaded.

In the current version of the included file, the selected map is:

```python
map_filename = 'scene_dynamic_obstacles.xml'
```

To run another environment, change this value to the desired XML file, for example:

```python
map_filename = 'scene_slope.xml'
```

or:

```python
map_filename = 'scene_perlin_washboard.xml'
```

The selected filename is resolved relative to the `simulation/` directory.

> **Note:** The original draft refers to line 224. Since line numbers may change as the file is edited, searching for `map_filename` is safer than relying on a fixed line number.

### 2. Initialize the robot simulation

`simulate_robot.py` loads the selected MuJoCo scene, initializes the simulation data structures, and prepares the robot state required for control and visualization.

The scene files include the robot model through the shared robot XML/CAD assets.

### 3. Run the controller inside the simulation loop

The script contains the main control and simulation update loop.

During the loop, the robot state is read from the simulator, control commands are calculated and applied to the actuators, and the simulation advances step by step.

The included comments indicate LQR-based motor control behavior, including motor-speed updates performed by the controller.

### 4. Handle dynamic obstacles

The script imports:

```python
from obstacle_controller import DynamicObstacleManager
```

When a dynamic-obstacle map is used, this manager can update obstacle positions during the simulation so that the environment changes while the robot is operating.

This makes `simulate_robot.py` the integration point between:

- robot dynamics,
- controller execution,
- map selection,
- simulation stepping,
- visualization, and
- dynamic environment updates.

### 5. Support visual simulation

The script is designed to be run with graphical visualization. Therefore, the display/X server setup described below must be completed before launching MuJoCo in the Windows + WSL/XLaunch workflow described in the original setup notes.

## Recommended workflow for adding a new MuJoCo map

1. Create or generate the new XML map in `src/simulation/`.
2. Confirm that the scene includes the required robot model and valid MuJoCo assets.
3. Set `map_filename` in `simulate_robot.py` to the new XML filename.
4. Run `simulate_robot.py`.
5. If the map includes moving obstacles, verify that the dynamic obstacle generation and controller modules are configured consistently.

---

# Running the Simulations

## XLaunch setup

Before starting a graphical simulation, run **XLaunch** for visualization.

Use the following settings:

1. **Display settings:** Select **Multiple windows**, then click **Next**.
2. **Client startup:** Select **Start no client**, then click **Next**.
3. **Extra settings:** **Enable `Disable access control`**.

> **Important:** The `Disable access control` option must be checked.

---

# Running MuJoCo

1. Open an Ubuntu terminal.
2. Set the display environment variable:

```bash
export DISPLAY=$(route.exe print | grep 0.0.0.0 | head -1 | awk '{print $4}'):0.0
```

3. Move to the project root:

```bash
cd ~/State_estimation
```

4. Activate the Python virtual environment:

```bash
source venv/bin/activate
```

5. Move to the simulation directory:

```bash
cd ~/State_estimation/src/simulation
```

6. Start Docker Desktop.

7. Run the project container:

```bash
docker compose run --rm state-estimation bash
```

8. Start the simulation:

```bash
python3 src/simulation/simulate_robot.py
```

> Depending on the container's working directory configuration, the final command may need to be run from the project root inside the container. Use the repository's existing path structure when launching the script.

## Selecting a MuJoCo world

Open `simulate_robot.py` in VS Code and change the `map_filename` value to the desired MuJoCo XML map.

Example:

```python
map_filename = 'scene_dynamic_obstacles.xml'
```

---

# Running Gazebo

> **Important:** Start XLaunch first before running Gazebo.

Open an Ubuntu terminal and run:

```bash
cd ~/State_estimation
```

Then start the container:

```bash
docker compose run --rm state-estimation
```

## Selecting a Gazebo world

Change the final world-selection line in `compose.yaml` to the desired Gazebo world.

If you create or modify an SDF world, make sure the SDF file is copied into the `State_estimation/worlds/` directory before running the simulation.

---

# Additional Included Files

The `scripts/` directory also contains utilities related to LQR dataset collection, model inspection, state reading, gain calculation, and headless testing.

The `simulation/` directory additionally contains robot XML/URDF assets, mesh files, GUI/testing utilities, LQR-related scripts, and generated map assets.

---

# Summary

This package provides a collection of Gazebo and MuJoCo environments for evaluating robot state estimation, balancing, and controller performance under different conditions, including:

- flat terrain,
- slopes,
- high- and low-friction surfaces,
- mud and ice,
- bumps and uneven terrain,
- Perlin-style randomized washboard terrain,
- walls and mazes,
- pits,
- static and moving obstacles,
- wind disturbances, and
- dynamic wind conditions.

For MuJoCo-based experiments, **`simulate_robot.py` is the primary entry point** and should be the first file to inspect when changing the simulation map or understanding how robot control, simulation stepping, and dynamic environments are integrated.
