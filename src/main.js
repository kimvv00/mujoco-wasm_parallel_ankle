import './style.css';

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import loadMujoco from 'mujoco-js';

const statusEl = document.getElementById('status');
const canvas = document.getElementById('canvas');
const jointLogEl = document.getElementById('jointLog');
const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const actGroupsEl = document.getElementById('actGroups');
const actGroupLabelEl = document.getElementById('actGroupLabel');
const actuatorsEl = document.getElementById('actuators');

// Kinematics export UI
const kinGroupBarEl = document.getElementById('kinGroupBar');
const kinGroupLabelEl = document.getElementById('kinGroupLabel');
const kinActListEl = document.getElementById('kinActList');
const btnExportPy = document.getElementById('btnExportPy');
const kinHintEl = document.getElementById('kinHint');

// ROM mapping UI
const btnScanROM = document.getElementById('btnScanROM');
const romStatusEl = document.getElementById('romStatus');
const btnDownloadROM = document.getElementById('btnDownloadROM');

const btnLoad = document.getElementById('btnLoad');
const btnZero = document.getElementById('btnZero');
const simSpeedSel = document.getElementById('simSpeed');
const btnPlay = document.getElementById('btnPlay');
const btnPause = document.getElementById('btnPause');
const btnStep = document.getElementById('btnStep');
const btnReset = document.getElementById('btnReset');

let mujoco = null;
let model = null;
let data = null;

// Name maps (because mujoco-js may not expose mj_id2name reliably)
let actuatorIdToName = new Map();
let actuatorIdToDrivenJointName = new Map();
let jointIdToName = new Map();
let jointNameList = []; // [{id,name}]
let running = true;
let activeActuatorGroup = null; // null = all, else 0-5
let simSpeed = 1.0;
let lastT = performance.now();
let simAcc = 0;

let activeKinGroup = 0; // 0 or 1
let kinActuatorIndices = []; // all actuators in selected group
let kinActuatorValues = new Map(); // actuator index -> numeric value
let kinActuatorRes = new Map(); // actuator index -> resolution for grid scan

let romMapping = null;

// three.js state
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f14);

const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 100);
camera.position.set(2.5, 1.8, 2.5);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.8, 0);
controls.update();

const hemi = new THREE.HemisphereLight(0xffffff, 0x223344, 1.0);
scene.add(hemi);
const dir = new THREE.DirectionalLight(0xffffff, 1.2);
dir.position.set(3, 5, 2);
scene.add(dir);

const grid = new THREE.GridHelper(10, 20, 0x223344, 0x112233);
grid.position.y = 0;
scene.add(grid);

// MuJoCo uses Z-up. three.js uses Y-up.
// Rotate a root group so MuJoCo (x,y,z) maps naturally into three's Y-up view.
const worldGroup = new THREE.Group();
worldGroup.rotation.x = -Math.PI / 2;
scene.add(worldGroup);

const geomMeshes = [];

function setStatus(msg) {
  statusEl.textContent = msg;
}

function resize() {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);

function ensureFS() {
  // mount MEMFS once
  if (!mujoco) return;
  const FS = mujoco.FS;
  try { FS.mkdir('/working'); } catch (_) {}
  try { FS.mount(mujoco.MEMFS, { root: '.' }, '/working'); } catch (_) {}
}

function clearModel() {
  for (const m of geomMeshes) {
    worldGroup.remove(m);
    m.geometry?.dispose?.();
    if (m.material?.dispose) m.material.dispose();
  }
  geomMeshes.length = 0;

  // Clean up mujoco objects
  if (data) {
    try { data.delete(); } catch (_) {}
    data = null;
  }
  if (model) {
    try { model.delete(); } catch (_) {}
    model = null;
  }

  actuatorIdToName = new Map();
  actuatorIdToDrivenJointName = new Map();

  activeActuatorGroup = null;
  actGroupsEl.style.display = 'none';
  actGroupsEl.innerHTML = '';
  actGroupLabelEl.style.display = 'none';
  actGroupLabelEl.textContent = '';
  actuatorsEl.innerHTML = '<div class="hint">Load a model with actuators to see sliders.</div>';

  kinGroupBarEl.style.display = 'none';
  kinGroupLabelEl.style.display = 'none';
  kinActListEl.innerHTML = '';
  kinHintEl.textContent = '';
}

function mjtGeomToString(t) {
  // MuJoCo mjtGeom enum (common values)
  const map = {
    0: 'plane',
    2: 'sphere',
    3: 'capsule',
    5: 'cylinder',
    6: 'box',
    7: 'mesh',
  };
  return map[t] ?? `geom(${t})`;
}

function getVec(arr, i, stride) {
  const o = i * stride;
  return [arr[o], arr[o + 1], arr[o + 2]];
}

function makeMaterialFromRGBA(rgba) {
  const [r, g, b, a] = rgba;
  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(r, g, b),
    roughness: 0.6,
    metalness: 0.05,
    transparent: a < 0.999,
    opacity: a,
  });
  return mat;
}

function buildGeomMeshes() {
  // Build meshes for common geom types.
  // NOTE: This is a minimal renderer; it ignores meshes/hfields.
  const ngeom = model.ngeom;

  const geom_type = model.geom_type;
  const geom_size = model.geom_size;
  const geom_rgba = model.geom_rgba;

  for (let i = 0; i < ngeom; i++) {
    const t = geom_type[i];
    const typeStr = mjtGeomToString(t);

    // Skip planes and unsupported types
    if (typeStr === 'plane' || typeStr === 'mesh') continue;

    // geom_size is (ngeom x 3)
    const [sx, sy, sz] = getVec(geom_size, i, 3);

    let threeGeom = null;
    if (typeStr === 'sphere') {
      threeGeom = new THREE.SphereGeometry(sx, 20, 16);
    } else if (typeStr === 'box') {
      threeGeom = new THREE.BoxGeometry(2 * sx, 2 * sy, 2 * sz);
    } else if (typeStr === 'cylinder') {
      // MuJoCo cylinder: size = (radius, half-length, _)
      const radius = sx;
      const half = sy;
      threeGeom = new THREE.CylinderGeometry(radius, radius, 2 * half, 20);
      // three.js cylinder is along Y; MuJoCo cylinder axis is along Z.
      threeGeom.rotateX(Math.PI / 2);
    } else if (typeStr === 'capsule') {
      // capsule: size=(radius, half-length, _)
      const radius = sx;
      const half = sy;
      // approximate with cylinder+2 spheres via CapsuleGeometry if available
      if (THREE.CapsuleGeometry) {
        threeGeom = new THREE.CapsuleGeometry(radius, 2 * half, 8, 16);
        // CapsuleGeometry is along Y, rotate to Z
        threeGeom.rotateX(Math.PI / 2);
      } else {
        const cyl = new THREE.CylinderGeometry(radius, radius, 2 * half, 16);
        cyl.rotateX(Math.PI / 2);
        const sph = new THREE.SphereGeometry(radius, 16, 12);
        // Merge (rough): create group instead (fallback)
        const grp = new THREE.Group();
        const mat = makeMaterialFromRGBA(getVec(geom_rgba, i, 4));
        const mc = new THREE.Mesh(cyl, mat);
        const ms1 = new THREE.Mesh(sph, mat);
        const ms2 = new THREE.Mesh(sph, mat);
        ms1.position.z = half;
        ms2.position.z = -half;
        grp.add(mc, ms1, ms2);
        geomMeshes.push(grp);
        worldGroup.add(grp);
        continue;
      }
    } else {
      // Unknown geom type
      continue;
    }

    const rgba = [geom_rgba[i * 4 + 0], geom_rgba[i * 4 + 1], geom_rgba[i * 4 + 2], geom_rgba[i * 4 + 3]];
    const mat = makeMaterialFromRGBA(rgba);
    const mesh = new THREE.Mesh(threeGeom, mat);
    geomMeshes.push(mesh);
    worldGroup.add(mesh);
  }
}

function mat9ToQuat(m) {
  // MuJoCo xmat/geom_xmat: 3x3 row-major
  const te = [
    m[0], m[3], m[6], 0,
    m[1], m[4], m[7], 0,
    m[2], m[5], m[8], 0,
    0, 0, 0, 1,
  ];
  const mat4 = new THREE.Matrix4();
  mat4.fromArray(te);
  const q = new THREE.Quaternion();
  q.setFromRotationMatrix(mat4);
  return q;
}

function updateGeomMeshes() {
  if (!data || !model) return;

  const ngeom = model.ngeom;
  const geom_type = model.geom_type;
  const geom_xpos = data.geom_xpos;
  const geom_xmat = data.geom_xmat;

  let meshIdx = 0;
  for (let i = 0; i < ngeom; i++) {
    const t = geom_type[i];
    const typeStr = mjtGeomToString(t);
    if (typeStr === 'plane' || typeStr === 'mesh') continue;

    const m = geomMeshes[meshIdx++];
    if (!m) break;

    const px = geom_xpos[i * 3 + 0];
    const py = geom_xpos[i * 3 + 1];
    const pz = geom_xpos[i * 3 + 2];

    const rm = [
      geom_xmat[i * 9 + 0], geom_xmat[i * 9 + 1], geom_xmat[i * 9 + 2],
      geom_xmat[i * 9 + 3], geom_xmat[i * 9 + 4], geom_xmat[i * 9 + 5],
      geom_xmat[i * 9 + 6], geom_xmat[i * 9 + 7], geom_xmat[i * 9 + 8],
    ];

    m.position.set(px, py, pz);
    m.quaternion.copy(mat9ToQuat(rm));
  }
}

function getActuatorName(i) {
  // Prefer map extracted from the XML, since mujoco-js may not expose mj_id2name reliably.
  if (actuatorIdToName?.has?.(i)) return actuatorIdToName.get(i);
  return `ctrl[${i}]`;
}

function getActuatorGroup(i) {
  // MuJoCo supports actuator group 0..5 for UI filtering.
  try {
    const g = model?.actuator_group?.[i];
    if (Number.isFinite(g)) return g;
  } catch (_) {}
  return 0;
}

function buildActuatorGroupBar(groupsPresent) {
  actGroupsEl.innerHTML = '';
  if (!groupsPresent.length) {
    actGroupsEl.style.display = 'none';
    actGroupLabelEl.style.display = 'none';
    return;
  }
  actGroupsEl.style.display = 'flex';

  const mkBtn = (txt, groupVal) => {
    const b = document.createElement('button');
    b.textContent = txt;
    const isActive = (groupVal === null) ? (activeActuatorGroup === null) : (activeActuatorGroup === groupVal);
    if (isActive) b.classList.add('active');
    b.addEventListener('click', () => {
      activeActuatorGroup = groupVal;
      // Reset simulator state when switching groups (so controls/poses don't carry over).
      if (model && data) {
        mujoco.mj_resetData(model, data);
        simAcc = 0;
        lastT = performance.now();
      }
      buildActuatorUI();
      setStatus('Reset (group switch)');
    });
    return b;
  };

  actGroupsEl.appendChild(mkBtn('All', null));
  for (const g of groupsPresent) {
    actGroupsEl.appendChild(mkBtn(`Group ${g}`, g));
  }

  // Label
  actGroupLabelEl.style.display = 'block';
  actGroupLabelEl.textContent = (activeActuatorGroup === null) ? 'Showing actuators: All groups' : `Showing actuators: Group ${activeActuatorGroup}`;
}

function buildKinGroupBar(groupsPresent) {
  // Only show 0/1 since that's what you said your model uses.
  const has0 = groupsPresent.includes(0);
  const has1 = groupsPresent.includes(1);
  if (!(has0 || has1)) {
    kinGroupBarEl.style.display = 'none';
    kinGroupLabelEl.style.display = 'none';
    kinHintEl.textContent = 'No actuator groups 0/1 found in this model.';
    return;
  }

  kinGroupBarEl.style.display = 'flex';
  kinGroupBarEl.innerHTML = '';

  const mk = (g) => {
    const b = document.createElement('button');
    b.textContent = `Group ${g}`;
    if (activeKinGroup === g) b.classList.add('active');
    b.addEventListener('click', () => {
      activeKinGroup = g;
      populateKinActuatorInputs();
      buildKinGroupBar(groupsPresent);
    });
    return b;
  };

  if (has0) kinGroupBarEl.appendChild(mk(0));
  if (has1) kinGroupBarEl.appendChild(mk(1));

  kinGroupLabelEl.style.display = 'block';
  const outGroup = (activeKinGroup === 0) ? 1 : 0;
  kinGroupLabelEl.textContent = `Input group: ${activeKinGroup}  →  Output group: ${outGroup}`;
}

function getActuatedJointNameForActuator(i) {
  // Prefer map extracted from XML actuator tags: joint="...".
  if (actuatorIdToDrivenJointName?.has?.(i)) return actuatorIdToDrivenJointName.get(i);
  return null;
}

function populateKinActuatorInputs() {
  kinActListEl.innerHTML = '';
  kinActuatorIndices = [];

  if (!model) {
    kinHintEl.textContent = 'Load a model first.';
    return;
  }

  const nu = model.nu || 0;
  const items = [];
  for (let i = 0; i < nu; i++) {
    const g = getActuatorGroup(i);
    if (g !== activeKinGroup) continue;
    const aName = getActuatorName(i);
    items.push({ i, label: aName });
  }

  if (!items.length) {
    kinHintEl.textContent = `No actuators found in group ${activeKinGroup}.`;
    return;
  }

  // Keep existing values if present, else init to 0.
  for (const it of items) {
    kinActuatorIndices.push(it.i);
    if (!kinActuatorValues.has(it.i)) kinActuatorValues.set(it.i, 0);
    if (!kinActuatorRes.has(it.i)) kinActuatorRes.set(it.i, 21);

    const row = document.createElement('div');
    row.style.display = 'grid';
    row.style.gridTemplateColumns = '1fr 90px 78px';
    row.style.gap = '8px';
    row.style.alignItems = 'center';

    const lab = document.createElement('div');
    lab.style.fontSize = '12px';
    lab.style.color = '#cfe0f5';
    lab.textContent = it.label;

    const inpWrap = document.createElement('div');
    const inpLabel = document.createElement('div');
    inpLabel.className = 'hint';
    inpLabel.style.fontSize = '11px';
    inpLabel.style.marginBottom = '4px';
    inpLabel.textContent = 'ctrl';

    const inp = document.createElement('input');
    inp.type = 'number';
    inp.step = '0.001';
    inp.value = String(kinActuatorValues.get(it.i) ?? 0);
    inp.title = 'Commanded value (actuator ctrl)';

    inp.addEventListener('input', () => {
      kinActuatorValues.set(it.i, Number(inp.value));
    });

    inpWrap.appendChild(inpLabel);
    inpWrap.appendChild(inp);

    const resWrap = document.createElement('div');
    const resLabel = document.createElement('div');
    resLabel.className = 'hint';
    resLabel.style.fontSize = '11px';
    resLabel.style.marginBottom = '4px';
    resLabel.textContent = 'res';

    const resInp = document.createElement('input');
    resInp.type = 'number';
    resInp.min = '3';
    resInp.max = '401';
    resInp.step = '1';
    resInp.value = String(kinActuatorRes.get(it.i) ?? 21);
    resInp.title = 'Grid resolution for this actuator (ROM scan)';

    resInp.addEventListener('input', () => {
      const v = Math.max(3, Math.min(401, Number(resInp.value) || 21));
      kinActuatorRes.set(it.i, v);
    });

    resWrap.appendChild(resLabel);
    resWrap.appendChild(resInp);

    row.appendChild(lab);
    row.appendChild(inpWrap);
    row.appendChild(resWrap);
    kinActListEl.appendChild(row);
  }

  kinHintEl.textContent = `Export generates a Python template for group ${activeKinGroup}→${(activeKinGroup===0)?1:0}. (“ctrl” is the command value; “res” is the grid resolution.)`;
}

function buildPythonExportText() {
  if (!model) return '# No model loaded\n';

  const nu = model.nu || 0;
  const njnt = model.njnt || 0;

  const inGroup = activeKinGroup;
  const outGroup = (inGroup === 0) ? 1 : 0;

  // Actuators in the selected (input) group
  const inActs = [];
  for (let i = 0; i < nu; i++) {
    if (getActuatorGroup(i) !== inGroup) continue;
    const aName = getActuatorName(i);
    const jName = getActuatedJointNameForActuator(i);
    inActs.push({ i, aName, jName });
  }

  // Joints driven by actuators in the *other* group (output)
  const outJointIds = new Set();
  try {
    const trn = model.actuator_trnid;
    if (trn) {
      for (let i = 0; i < nu; i++) {
        if (getActuatorGroup(i) !== outGroup) continue;
        const jid = trn[i * 2 + 0];
        if (Number.isFinite(jid) && jid >= 0) outJointIds.add(jid);
      }
    }
  } catch (_) {}

  const outJoints = [];
  for (let jid = 0; jid < njnt; jid++) {
    if (!outJointIds.has(jid)) continue;
    let nm = null;
    try {
      if (mujoco?.mj_id2name && mujoco?.mjtObj?.mjOBJ_JOINT !== undefined) {
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid);
      }
    } catch (_) {}
    outJoints.push(nm || `joint_${jid}`);
  }

  const modelHint = 'model.xml  # set this to your MJCF path';

  // Create a dict literal for default input values
  const defaults = inActs.map(a => {
    const v = kinActuatorValues.get(a.i) ?? 0;
    return `    "${a.aName}": ${Number(v)}`;
  }).join(',\n');

  const outHint = outJoints.length ? outJoints.join(', ') : '(could not infer output joints; check actuator_trnid/group tags)';

  return `"""\nAuto-exported template from mjwasm viewer.\n\nTask: Provide actuator values for ALL actuators in group ${inGroup}; compute consistent passive joint angles, and return the joint angles driven by group ${outGroup}.\n\nHow it works:\n- Set data.ctrl for actuators in the selected group\n- Step the simulation for a short settling window (so equality constraints / couplings can converge)\n- Read joint qpos for the joints associated with the other group\n\nOutput joints (inferred from group ${outGroup} actuators): ${outHint}\n\nNotes:\n- This assumes your actuators are driven through ctrl (e.g., motor/position actuators).\n- If your setup is purely kinematic (you want to directly set joint qpos), you can replace the ctrl+step block with directly writing data.qpos and calling mj_forward.\n"""\n\nimport mujoco\nimport os\nimport numpy as np\nimport time\n\nMODEL_PATH = os.path.join(os.path.dirname(__file__), "fourbar.xml")\n\n\ndef solve_other_group_joints(input_actuators: dict[str, float], settle_time: float = 1.0, vel_tol: float = 1e-6):\n    t0 = time.perf_counter()\n    model = mujoco.MjModel.from_xml_path(MODEL_PATH)\n    data = mujoco.MjData(model)\n\n    # Apply commanded values (actuator ctrl) for actuators in the selected group\n    for act_name, commanded_value in input_actuators.items():\n        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)\n        data.ctrl[act_id] = float(commanded_value)\n\n    # Let the system settle so passive joints move to satisfy constraints\n    h = float(model.opt.timestep)\n    max_steps = int(max(1, settle_time / h))\n    for _ in range(max_steps):\n        mujoco.mj_step(model, data)\n        if data.qvel.size and float(np.max(np.abs(data.qvel))) < vel_tol:\n            break\n\n    # Ensure derived quantities are up to date\n    mujoco.mj_forward(model, data)\n\n    # Read joint angles from the other group\n    out = {}\n    for act_id in range(model.nu):\n        # group filtering relies on MJCF group tags; if absent, remove this block and hand-pick joints\n        if int(model.actuator_group[act_id]) != ${outGroup}:\n            continue\n        joint_id = int(model.actuator_trnid[act_id, 0])\n        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)\n        qadr = int(model.jnt_qposadr[joint_id])\n        out[jname] = float(data.qpos[qadr])\n\n    elapsed = time.perf_counter() - t0\n    return out, elapsed\n\n\nif __name__ == "__main__":\n    # Defaults exported from the viewer\n    input_actuators = {\n${defaults}\n    }\n\n    res, elapsed = solve_other_group_joints(input_actuators)\n    print(f"solve_other_group_joints took {elapsed*1000:.2f} ms")\n    for k, v in res.items():\n        print(k, v)\n`;
}

function downloadText(filename, text, mime = 'text/plain;charset=utf-8') {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

btnExportPy.addEventListener('click', () => {
  if (!model) {
    kinHintEl.textContent = 'Load a model first.';
    return;
  }
  if (!kinActuatorIndices.length) {
    kinHintEl.textContent = 'No actuators found in the selected group.';
    return;
  }
  const py = buildPythonExportText();
  downloadText('mujoco_group_kinematics_export.py', py);
  kinHintEl.textContent = 'Downloaded mujoco_group_kinematics_export.py';
});

function maxAbs(arr) {
  let m = 0;
  for (let i = 0; i < arr.length; i++) {
    const x = Math.abs(arr[i]);
    if (x > m) m = x;
  }
  return m;
}

function getJointQposByName(name) {
  // Requires mj_name2id for joints.
  if (!mujoco?.mj_name2id || mujoco?.mjtObj?.mjOBJ_JOINT === undefined) return null;
  try {
    const jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name);
    if (!Number.isFinite(jid) || jid < 0) return null;
    const adr = model.jnt_qposadr[jid];
    return data.qpos[adr];
  } catch (_) {
    return null;
  }
}

function updateJointLog() {
  if (!model || !data) {
    jointLogEl.textContent = '';
    return;
  }
  const lines = [];
  const maxLines = 30;
  const nj = model.njnt || 0;
  const n = Math.min(nj, maxLines);
  for (let i = 0; i < n; i++) {
    const j = jointNameList[i] || { id: i, name: `joint[${i}]` };
    const adr = model.jnt_qposadr[j.id];
    const q = data.qpos[adr];
    lines.push(`${j.name}: ${Number(q).toFixed(4)}`);
  }
  if (nj > maxLines) lines.push(`… (${nj - maxLines} more)`);
  jointLogEl.textContent = lines.join('\n');
}

function settleSim(settleTimeSec = 1.0, velTol = 1e-6) {
  const h = model.opt?.timestep ?? 0.002;
  const maxSteps = Math.max(1, Math.floor(settleTimeSec / h));
  for (let s = 0; s < maxSteps; s++) {
    mujoco.mj_step(model, data);
    if (data.qvel && data.qvel.length) {
      if (maxAbs(data.qvel) < velTol) break;
    }
  }
  mujoco.mj_forward(model, data);
}

function getOutputJointNames(outGroup) {
  // Output joints are joints driven by actuators in outGroup.
  const names = [];
  for (let a = 0; a < model.nu; a++) {
    if (Number(model.actuator_group[a]) !== outGroup) continue;
    // Preferred: joint name from XML map
    const jn = actuatorIdToDrivenJointName.get(a);
    if (jn && !names.includes(jn)) names.push(jn);
  }
  return names;
}

function buildROMGridPythonText() {
  if (!model) return '# No model loaded\n';

  const inGroup = activeKinGroup;
  const outGroup = (inGroup === 0) ? 1 : 0;

  // Actuators in input group with per-actuator resolution
  const inActs = [];
  for (let a = 0; a < model.nu; a++) {
    if (Number(model.actuator_group[a]) !== inGroup) continue;
    const name = getActuatorName(a);
    const lo = model.actuator_ctrlrange?.[a * 2 + 0] ?? -1;
    const hi = model.actuator_ctrlrange?.[a * 2 + 1] ?? 1;
    const res = Math.max(3, Math.min(401, Number(kinActuatorRes.get(a) ?? 21)));
    const v0 = Number(kinActuatorValues.get(a) ?? 0);
    inActs.push({ id: a, name, lo, hi, res, v0 });
  }

  const outJointNames = getOutputJointNames(outGroup);

  const axes = inActs.map(a => {
    return `    "${a.name}": {"range": [${a.lo}, ${a.hi}], "resolution": ${a.res}}`;
  }).join(',\n');

  const defaults = inActs.map(a => `    "${a.name}": ${a.v0}`).join(',\n');

  const outNames = outJointNames.length ? outJointNames.map(x => `"${x}"`).join(', ') : '';

  return `"""\nROM grid scan script (auto-exported from mjwasm viewer).\n\n- Uses MuJoCo to sweep ALL actuators in input group ${inGroup} over their ctrlrange.\n- Grid resolution is configured per actuator.\n- Reuses the same solve_other_group_joints(...) function (ctrl + step to settle).\n\nOutputs:\n- rom_mapping_grid.json (axes + samples + outputs)\n\nWARNING: grid size grows multiplicatively.\n"""\n\nimport os\nimport json\nimport time\nimport itertools\nimport numpy as np\nimport mujoco\n\n# tqdm-ish progress bar (optional)\ntry:\n    from tqdm import tqdm\nexcept Exception:\n    tqdm = None\n\nMODEL_PATH = os.path.join(os.path.dirname(__file__), "fourbar.xml")\n\nAXES = {\n${axes}\n}\n\nOUTPUT_JOINTS = [${outNames}]\n\n\ndef solve_other_group_joints(input_actuators: dict[str, float], settle_time: float = 1.0, vel_tol: float = 1e-6):\n    t0 = time.perf_counter()\n    model = mujoco.MjModel.from_xml_path(MODEL_PATH)\n    data = mujoco.MjData(model)\n\n    for act_name, commanded_value in input_actuators.items():\n        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)\n        data.ctrl[act_id] = float(commanded_value)\n\n    h = float(model.opt.timestep)\n    max_steps = int(max(1, settle_time / h))\n    for _ in range(max_steps):\n        mujoco.mj_step(model, data)\n        if data.qvel.size and float(np.max(np.abs(data.qvel))) < vel_tol:\n            break\n\n    mujoco.mj_forward(model, data)\n\n    # Return requested joint angles\n    out = {}\n    for jn in OUTPUT_JOINTS:\n        if not jn:\n            continue\n        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)\n        qadr = int(model.jnt_qposadr[jid])\n        out[jn] = float(data.qpos[qadr])\n\n    elapsed = time.perf_counter() - t0\n    return out, elapsed\n\n\ndef grid_scan():\n    # Build grid values per actuator\n    names = list(AXES.keys())\n    grids = []\n    for n in names:\n        lo, hi = AXES[n]["range"]\n        r = int(AXES[n]["resolution"])\n        grids.append(np.linspace(lo, hi, r).tolist())\n\n    total = 1\n    for g in grids:\n        total *= len(g)\n    print("Grid size:", total, "(product of per-actuator resolutions)")\n\n    samples = []\n    t_sum = 0.0\n    t_max = 0.0\n
    it = itertools.product(*grids)\n    if tqdm is not None:\n        it = tqdm(it, total=total, desc="grid")\n\n    for idx, vals in enumerate(it):\n        inp = dict(zip(names, [float(v) for v in vals]))\n        out, dt = solve_other_group_joints(inp)\n        t_sum += dt\n        t_max = max(t_max, dt)\n        samples.append({"input": inp, "output": out, "solve_ms": dt * 1000.0})\n\n        # fallback progress if tqdm isn't installed\n        if tqdm is None and (idx + 1) % max(1, total // 50) == 0:\n            print(f"Progress: {idx+1}/{total} ({(idx+1)/total*100:.1f}%)")\n\n    print(f"Avg solve: {(t_sum/len(samples))*1000:.2f} ms, max: {t_max*1000:.2f} ms")\n\n    return {\n        "model_path": MODEL_PATH,\n        "axes": AXES,\n        "output_joints": OUTPUT_JOINTS,\n        "samples": samples,\n    }\n\n\nif __name__ == "__main__":\n    # Example defaults from the viewer (you can edit these)\n    default_input = {\n${defaults}\n    }\n    print("Default input:", default_input)\n\n    mapping = grid_scan()\n    out_path = os.path.join(os.path.dirname(__file__), "rom_mapping_grid.json")\n    with open(out_path, "w") as f:\n        json.dump(mapping, f, indent=2)\n    print("Wrote", out_path)\n`;
}

function buildROMVizPythonText() {
  if (!model) return '# No model loaded\n';

  const inGroup = activeKinGroup;
  const outGroup = (inGroup === 0) ? 1 : 0;

  // Actuators in input group
  const inActs = [];
  for (let a = 0; a < model.nu; a++) {
    if (Number(model.actuator_group[a]) !== inGroup) continue;
    inActs.push({ id: a, name: getActuatorName(a), res: Math.max(3, Math.min(401, Number(kinActuatorRes.get(a) ?? 21))) });
  }

  if (inActs.length !== 2) {
    return '# Visualization script is generated only when the input group has exactly 2 actuators.\n';
  }

  const a0 = inActs[0].name;
  const a1 = inActs[1].name;

  return `"""\nVisualize ROM grid scan results.\n\nReads: rom_mapping_grid.json (from mujoco_rom_grid_scan.py)\nShows: 3D scatter for each output joint (no heatmap).\n\nUsage:\n  python rom_viz.py\n\nDependencies:\n  pip install matplotlib numpy\n"""\n\nimport os\nimport json\nimport numpy as np\nimport matplotlib.pyplot as plt\nfrom mpl_toolkits.mplot3d import Axes3D  # noqa: F401\n\nHERE = os.path.dirname(__file__)\nPATH = os.path.join(HERE, "rom_mapping_grid.json")\n\n\ndef load():\n    with open(PATH, "r") as f:\n        j = json.load(f)\n    return j\n\n\ndef main():\n    j = load()\n    axes = j["axes"]\n    names = list(axes.keys())\n    if len(names) != 2:\n        raise RuntimeError(f"Expected 2 axes, got {len(names)}")\n\n    a0, a1 = names[0], names[1]\n    r0 = int(axes[a0]["resolution"])\n    r1 = int(axes[a1]["resolution"])\n    lo0, hi0 = axes[a0]["range"]\n    lo1, hi1 = axes[a1]["range"]\n\n    xs = np.linspace(lo0, hi0, r0)\n    ys = np.linspace(lo1, hi1, r1)\n\n    samples = j["samples"]\n    if len(samples) != r0 * r1:\n        print("Warning: sample count doesn't match resolution product.")\n\n    out_joints = j.get("output_joints", [])\n    if not out_joints:\n        # infer from first sample
        out_joints = list(samples[0]["output"].keys())\n\n    # Build grids per joint
    for joint in out_joints:\n        Z = np.zeros((r0, r1), dtype=float)\n        X = np.zeros((r0, r1), dtype=float)\n        Y = np.zeros((r0, r1), dtype=float)\n\n        idx = 0\n        for i in range(r0):\n            for k in range(r1):\n                s = samples[idx]\n                idx += 1\n                X[i, k] = float(s["input"][a0])\n                Y[i, k] = float(s["input"][a1])\n                Z[i, k] = float(s["output"].get(joint, float('nan')))
\n        # (heatmap removed)\n\n        # 3D scatter\n        fig = plt.figure(figsize=(6, 5))\n        ax = fig.add_subplot(111, projection='3d')\n        ax.set_title(f"{joint} 3D scatter")\n        ax.set_xlabel(a0)\n        ax.set_ylabel(a1)\n        ax.set_zlabel(joint)\n        ax.scatter(X.reshape(-1), Y.reshape(-1), Z.reshape(-1), c=Z.reshape(-1), s=8)\n\n    plt.show()\n\n\nif __name__ == "__main__":\n    main()\n`;
}

btnScanROM.addEventListener('click', () => {
  if (!model) {
    romStatusEl.textContent = 'Load a model first.';
    return;
  }
  const py = buildROMGridPythonText();
  downloadText('mujoco_rom_grid_scan.py', py);

  // If exactly 2 input actuators, also export a visualization script.
  const inActs = [];
  for (let a = 0; a < model.nu; a++) {
    if (Number(model.actuator_group[a]) !== activeKinGroup) continue;
    inActs.push(a);
  }
  if (inActs.length === 2) {
    const viz = buildROMVizPythonText();
    downloadText('rom_viz.py', viz);
    romStatusEl.textContent = 'Downloaded mujoco_rom_grid_scan.py and rom_viz.py';
  } else {
    romStatusEl.textContent = 'Downloaded mujoco_rom_grid_scan.py';
  }
});

btnDownloadROM.addEventListener('click', () => {
  if (!romMapping) return;
  const text = JSON.stringify(romMapping, null, 2);
  downloadText('rom_mapping.json', text, 'application/json;charset=utf-8');
});

function buildActuatorUI() {
  actuatorsEl.innerHTML = '';

  const nu = model.nu;
  if (!nu || nu <= 0) {
    actGroupsEl.style.display = 'none';
    actuatorsEl.innerHTML = '<div class="hint">No actuators (nu=0) in this model.</div>';
    return;
  }

  // Determine which groups exist.
  const groupSet = new Set();
  for (let i = 0; i < nu; i++) groupSet.add(getActuatorGroup(i));
  const groupsPresent = Array.from(groupSet).filter(g => g >= 0 && g <= 5).sort((a,b) => a-b);
  buildActuatorGroupBar(groupsPresent);

  // Kinematics export UI
  if (groupsPresent.includes(activeKinGroup) === false) {
    // prefer group 0 if present, else 1, else first
    if (groupsPresent.includes(0)) activeKinGroup = 0;
    else if (groupsPresent.includes(1)) activeKinGroup = 1;
    else activeKinGroup = groupsPresent[0] ?? 0;
  }
  buildKinGroupBar(groupsPresent);
  populateKinActuatorInputs();

  const rows = [];
  for (let i = 0; i < nu; i++) {
    const g = getActuatorGroup(i);
    if (activeActuatorGroup !== null && g !== activeActuatorGroup) continue;
    rows.push(i);
  }

  if (!rows.length) {
    actuatorsEl.innerHTML = '<div class="hint">No actuators in the selected group.</div>';
    return;
  }

  for (const i of rows) {
    const row = document.createElement('div');
    row.className = 'actRow';

    const left = document.createElement('div');

    const label = document.createElement('label');
    const name = getActuatorName(i);
    const g = getActuatorGroup(i);
    label.textContent = `${name}  (g${g})`;

    const val = document.createElement('div');
    val.className = 'actVal';
    val.textContent = (data?.ctrl?.[i] ?? 0).toFixed(3);

    left.appendChild(label);
    left.appendChild(val);

    const slider = document.createElement('input');
    slider.type = 'range';

    const lo = (model.actuator_ctrlrange && model.actuator_ctrlrange.length >= (i * 2 + 2))
      ? Number(model.actuator_ctrlrange[i * 2 + 0])
      : -1;
    const hi = (model.actuator_ctrlrange && model.actuator_ctrlrange.length >= (i * 2 + 2))
      ? Number(model.actuator_ctrlrange[i * 2 + 1])
      : 1;

    slider.min = String(lo);
    slider.max = String(hi);
    slider.step = '0.001';
    slider.value = String(data?.ctrl?.[i] ?? 0);

    slider.addEventListener('input', () => {
      const x = Number(slider.value);
      data.ctrl[i] = x;
      val.textContent = x.toFixed(3);
    });

    row.appendChild(left);
    row.appendChild(slider);
    actuatorsEl.appendChild(row);
  }
}

function showDropzone(msg = null) {
  if (msg) {
    const strong = dropzone.querySelector('strong');
    if (strong) strong.textContent = msg;
  }
  dropzone.style.display = 'grid';
}

function hideDropzone() {
  dropzone.style.display = 'none';
}

function extractActuatorNamesFromXML(xmlText) {
  const out = [];
  try {
    const doc = new DOMParser().parseFromString(xmlText, 'text/xml');
    const nodes = Array.from(doc.querySelectorAll('actuator > *[name]'));
    for (const n of nodes) {
      const name = n.getAttribute('name');
      if (!name) continue;
      const joint = n.getAttribute('joint');
      out.push({ name, joint: joint || null });
    }
  } catch (_) {}
  return out;
}

function extractJointNamesFromXML(xmlText) {
  const out = [];
  try {
    const doc = new DOMParser().parseFromString(xmlText, 'text/xml');
    const nodes = Array.from(doc.querySelectorAll('joint[name]'));
    for (const n of nodes) {
      const name = n.getAttribute('name');
      if (!name) continue;
      out.push(name);
    }
  } catch (_) {}
  return out;
}

function buildNameMapsFromXML(xmlText) {
  actuatorIdToName = new Map();
  actuatorIdToDrivenJointName = new Map();
  jointIdToName = new Map();
  jointNameList = [];

  if (!model) return;

  const acts = extractActuatorNamesFromXML(xmlText);
  const joints = extractJointNamesFromXML(xmlText);

  // --- Actuators ---
  let resolved = 0;
  for (const a of acts) {
    try {
      if (mujoco?.mj_name2id && mujoco?.mjtObj?.mjOBJ_ACTUATOR !== undefined) {
        const id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a.name);
        if (Number.isFinite(id) && id >= 0) {
          actuatorIdToName.set(id, a.name);
          if (a.joint) actuatorIdToDrivenJointName.set(id, a.joint);
          resolved++;
        }
      }
    } catch (_) {}
  }
  if (resolved === 0 && acts.length && (model.nu || 0) > 0) {
    const n = Math.min(model.nu, acts.length);
    for (let i = 0; i < n; i++) {
      actuatorIdToName.set(i, acts[i].name);
      if (acts[i].joint) actuatorIdToDrivenJointName.set(i, acts[i].joint);
    }
  }

  // --- Joints ---
  let jResolved = 0;
  for (const name of joints) {
    try {
      if (mujoco?.mj_name2id && mujoco?.mjtObj?.mjOBJ_JOINT !== undefined) {
        const id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name);
        if (Number.isFinite(id) && id >= 0) {
          jointIdToName.set(id, name);
          jResolved++;
        }
      }
    } catch (_) {}
  }
  if (jResolved === 0 && joints.length && (model.njnt || 0) > 0) {
    const n = Math.min(model.njnt, joints.length);
    for (let i = 0; i < n; i++) jointIdToName.set(i, joints[i]);
  }

  for (let j = 0; j < (model.njnt || 0); j++) {
    const nm = jointIdToName.get(j) || `joint[${j}]`;
    jointNameList.push({ id: j, name: nm });
  }
}

async function loadXMLText(xmlText, filename = 'model.xml') {
  clearModel();
  ensureFS();

  mujoco.FS.writeFile(`/working/${filename}`, xmlText);

  setStatus('Compiling MJCF…');
  model = mujoco.MjModel.loadFromXML(`/working/${filename}`);
  data = new mujoco.MjData(model);

  // Build name maps (actuator names, joint targets)
  buildNameMapsFromXML(xmlText);

  // Hide dropzone once loaded
  hideDropzone();

  // Build render meshes + UI
  buildGeomMeshes();
  buildActuatorUI();

  // Reset sim time
  mujoco.mj_resetData(model, data);
  simAcc = 0;
  lastT = performance.now();

  // Recenter camera roughly
  controls.target.set(0, 0.8, 0);
  controls.update();

  setStatus(`Loaded: ${filename} (nq=${model.nq}, nv=${model.nv}, nu=${model.nu})`);
}

function step(n = 1) {
  if (!model || !data) return;
  for (let i = 0; i < n; i++) mujoco.mj_step(model, data);
}

function stepRealtime(dtSec) {
  if (!model || !data) return;
  const h = model.opt?.timestep ?? 0.002;
  // accumulate (scaled) wall time and step in fixed increments.
  simAcc += dtSec * simSpeed;
  const maxSteps = 50; // safety cap per frame
  let n = 0;
  while (simAcc >= h && n < maxSteps) {
    mujoco.mj_step(model, data);
    simAcc -= h;
    n++;
  }
}

function renderLoop() {
  resize();

  const now = performance.now();
  const dt = Math.min(0.05, Math.max(0, (now - lastT) / 1000));
  lastT = now;

  if (running) {
    stepRealtime(dt);
  }

  updateGeomMeshes();
  updateJointLog();
  renderer.render(scene, camera);
  requestAnimationFrame(renderLoop);
}

// Drag/drop handlers
function prevent(e) {
  e.preventDefault();
  e.stopPropagation();
}

dropzone.addEventListener('dragover', prevent);
dropzone.addEventListener('dragenter', prevent);
dropzone.addEventListener('drop', async (e) => {
  prevent(e);
  const file = e.dataTransfer.files?.[0];
  if (!file) return;
  const text = await file.text();
  await loadXMLText(text, file.name);
});

dropzone.addEventListener('click', () => fileInput.click());

btnLoad.addEventListener('click', () => {
  // Show overlay (so user sees what we're asking for) and open file picker.
  showDropzone('Choose a MuJoCo XML (MJCF) file');
  fileInput.value = '';
  fileInput.click();
});
fileInput.addEventListener('change', async () => {
  const file = fileInput.files?.[0];
  if (!file) {
    // If user canceled the picker, keep the overlay visible so they can try again.
    return;
  }
  const text = await file.text();
  await loadXMLText(text, file.name);
});

// Buttons
simSpeedSel.addEventListener('change', () => {
  simSpeed = Number(simSpeedSel.value) || 1;
  setStatus(`Speed: ${simSpeed}×`);
});

btnPlay.addEventListener('click', () => { running = true; lastT = performance.now(); setStatus('Running'); });
btnPause.addEventListener('click', () => { running = false; setStatus('Paused'); });
btnStep.addEventListener('click', () => { running = false; step(1); setStatus('Stepped'); });
btnZero.addEventListener('click', () => {
  if (!model || !data) return;
  const nu = model.nu || 0;
  for (let i = 0; i < nu; i++) data.ctrl[i] = 0;
  // Rebuild UI so sliders/values reflect the reset.
  buildActuatorUI();
  setStatus('Zeroed controls');
});

btnReset.addEventListener('click', () => {
  if (!model || !data) return;
  mujoco.mj_resetData(model, data);
  buildActuatorUI();
  setStatus('Reset');
});

// Boot
(async () => {
  setStatus('Loading MuJoCo WASM…');
  mujoco = await loadMujoco();
  ensureFS();

  setStatus('Ready. Use “Load XML” to open a model.');

  // Load a tiny default model so the canvas renders something.
  const defaultXML = `
<mujoco model="float_box">
  <option gravity="0 0 0" timestep="0.002"/>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <body name="box" pos="0 0 0">
      <joint name="free" type="free"/>
      <geom type="box" size="0.15 0.08 0.05" rgba="0.2 0.8 0.4 1"/>
    </body>
  </worldbody>
</mujoco>`;
  try {
    await loadXMLText(defaultXML, 'default.xml');
  } catch (err) {
    console.error(err);
    setStatus('Failed to load default model.');
  }

  renderLoop();
})();
