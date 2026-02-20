# mjwasm — MuJoCo WASM Local Viewer

A minimal MuJoCo-in-the-browser viewer (via `mujoco-js` + `three.js`) intended to run on a local/remote Ubuntu server (or any machine), while **visualizing on your laptop browser** via SSH port-forward.

It supports:
- Loading your own MJCF XML
- Basic visualization of common geom types (box/sphere/capsule/cylinder)
- Actuator control sliders with **real ctrl limits** and **actuator group filtering**
- Live **joint `qpos` overlay**
- Exporting **Python scripts** to solve coupled kinematics (via MuJoCo stepping/settling)
- Exporting a **ROM grid scan** script and (when 2D) an optional **3D scatter viz** script

> Note: This is intentionally a “minimal viewer”. External assets like `<mesh file=...>` / textures are not handled yet.

---

## Code structure (very brief)

- `index.html` — UI layout (top bar, canvas, sidebar panels)
- `src/main.js` — the app logic
  - MuJoCo WASM load + model compile from MJCF
  - three.js scene + geom rendering
  - actuator sliders + group filtering
  - kinematics export + ROM export (Python script generation)
- `src/style.css` — styling

---

## Installation

### Requirements
- Node.js + npm

On Ubuntu you can usually do:
```bash
sudo apt update
sudo apt install -y nodejs npm
```
(If your Node version is too old, use nvm or NodeSource; Vite likes newer Node.)

### Install dependencies
```bash
cd mjwasm
npm install
```

---

## Run (recommended workflow: render on laptop)

### 1) Start the dev server on the server
```bash
cd mjwasm
npm run dev -- --host 127.0.0.1 --port 5173
```

### 2) SSH port-forward from your laptop
```bash
ssh -L 5173:127.0.0.1:5173 <user>@<SERVER_HOSTNAME_OR_IP>
```

### 3) Open in your laptop browser
- http://127.0.0.1:5173/

Rendering happens on the laptop; the server just serves the web app.

---

## UI usage guide

### Load an MJCF XML
- Click **Load XML** (top bar) and pick an `.xml` MJCF file.
- (Drag/drop is also supported.)

### Simulation controls
Top bar:
- **Play / Pause / Step / Reset**
- **Speed** dropdown: scales realtime stepping
- **Zero ctrls**: sets all actuator `ctrl` to 0 and refreshes the slider UI

### Actuator controls
Right sidebar → **Actuator controls**:
- Filter which actuators you see by **group** (All / Group 0 / Group 1 …)
- Sliders use the model’s real `ctrlrange` limits when available.

> Note: For MuJoCo `<position ...>` actuators, slider value is the actuator **command (`ctrl`)**, not necessarily the instantaneous joint `qpos`.

### Live joint state overlay
Top-left overlay on the canvas shows real-time joint positions:
- `joint_name: qpos`

This helps debug whether the mechanism is settling toward commanded values.

---

## Python export: what it is / where to put it

In the sidebar → **Kinematics export**:
- Choose **Input group** (0 or 1)
- For each actuator in the input group:
  - **ctrl** (commanded value)
  - **res** (resolution used by ROM grid scan)

Buttons:

### Export Python
Downloads:
- `mujoco_group_kinematics_export.py`

Purpose:
- Template for solving coupled kinematics by:
  - applying actuator commands (`data.ctrl[...]`)
  - stepping/settling
  - reading output joint angles

**Where to put it:**
- Put the `.py` file in the **same folder as your XML** (default expects `fourbar.xml` next to it).
- If your XML has a different filename, edit `MODEL_PATH` inside the script.

### Export ROM grid scan (Python)
Downloads:
- `mujoco_rom_grid_scan.py`
- and **if the input group has exactly 2 actuators**: `rom_viz.py`

Purpose:
- `mujoco_rom_grid_scan.py` runs an N-D grid over input actuators (product of per-actuator resolutions) and writes:
  - `rom_mapping_grid.json`
- `rom_viz.py` loads `rom_mapping_grid.json` and shows a **3D scatter** per output joint.

**Where to put/run:**
- Put the scripts next to your XML (default expects `fourbar.xml` in the same folder).
- Run the scan script first:
  ```bash
  python mujoco_rom_grid_scan.py
  ```
- Then visualize:
  ```bash
  pip install numpy matplotlib
  python rom_viz.py
  ```

Progress bar:
- If you install tqdm, the scan script will show a proper progress bar:
  ```bash
  pip install tqdm
  ```

---

## Troubleshooting

### Dev server crashes with ENOSPC / file watch errors
This repo ignores `**/.venv/**` in `vite.config.js` to reduce watcher load.
If you still see ENOSPC errors, increase inotify limits or move large venvs outside the repo.

### External meshes/textures don’t show
Not supported yet. This viewer currently renders only simple geom primitives.

---

## License / notes
This is a personal utility viewer. Adapt freely for your workflow.
