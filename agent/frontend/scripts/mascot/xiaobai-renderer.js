import * as THREE from '/vendor/three/build/three.module.js';
import { GLTFExporter } from '/vendor/three/examples/jsm/exporters/GLTFExporter.js';

const COLUMNS = 8;
const ROWS = 12;
const CELL_WIDTH = 192;
const CELL_HEIGHT = 208;
const RENDER_SCALE = 2;
const ATLAS_WIDTH = COLUMNS * CELL_WIDTH;
const ATLAS_HEIGHT = ROWS * CELL_HEIGHT;
const BASELINE_Y = -2;

const degrees = THREE.MathUtils.degToRad;

const motionSpecs = [
  {
    id: 'sway',
    row: 0,
    loop: false,
    durations: [180, 160, 160, 180, 160, 160, 220, 320],
  },
  {
    id: 'wave',
    row: 1,
    loop: false,
    durations: [150, 150, 150, 150, 150, 150, 220, 360],
  },
  {
    id: 'nod',
    row: 2,
    loop: false,
    durations: [150, 150, 150, 150, 150, 150, 220, 360],
  },
  {
    id: 'cheer',
    row: 3,
    loop: false,
    durations: [150, 150, 150, 150, 150, 150, 220, 360],
  },
  {
    id: 'bow',
    row: 4,
    loop: false,
    durations: [160, 160, 160, 180, 180, 180, 220, 380],
  },
  {
    id: 'thinking',
    row: 5,
    loop: true,
    durations: [190, 190, 190, 190, 190, 190, 190, 260],
  },
  {
    id: 'waiting',
    row: 6,
    loop: true,
    durations: [260, 260, 260, 260, 260, 260, 260, 420],
  },
  {
    id: 'fold',
    row: 7,
    loop: false,
    durations: [160, 160, 180, 180, 200, 220, 260, 420],
  },
  {
    id: 'sleep',
    row: 8,
    loop: true,
    durations: [520, 420, 420, 560, 420, 420, 520, 760],
  },
  {
    id: 'curious',
    row: 9,
    loop: false,
    durations: [150, 160, 180, 210, 180, 160, 200, 360],
  },
  {
    id: 'flutter',
    row: 10,
    loop: false,
    durations: [110, 110, 110, 110, 110, 110, 170, 320],
  },
  {
    id: 'stretch',
    row: 11,
    loop: false,
    durations: [170, 180, 200, 220, 220, 180, 220, 380],
  },
];

const basePose = () => ({
  topX: 0,
  bottomX: 0,
  backX: 0,
  leftY: 0,
  rightY: 0,
  stageX: 0,
  stageY: 0.5,
  stageZ: 0,
  rotationX: 0,
  rotationY: 0,
  rotationZ: 0,
  scale: 1,
});

const pose = (overrides = {}) => ({ ...basePose(), ...overrides });

const foldPose = (overrides = {}) =>
  pose({
    topX: -90,
    bottomX: 90,
    backX: 90,
    leftY: -90,
    rightY: 90,
    stageY: -1.05,
    rotationX: 12,
    rotationY: -18,
    scale: 1.9,
    ...overrides,
  });

const posesByMotion = {
  sway: [
    pose(),
    pose({ rotationZ: -3, leftY: 22 }),
    pose({ rotationZ: -5, leftY: 38, rightY: -8 }),
    pose({ rotationZ: -2, leftY: 16 }),
    pose({ rotationZ: 3, rightY: -24 }),
    pose({ rotationZ: 5, leftY: 8, rightY: -38 }),
    pose({ rotationZ: 2, rightY: -14 }),
    pose(),
  ],
  wave: [
    pose(),
    pose({ rotationZ: -1, leftY: 24 }),
    pose({ rotationZ: -2, leftY: 58 }),
    pose({ rotationZ: -1, leftY: 28 }),
    pose({ rotationZ: -2, leftY: 66 }),
    pose({ rotationZ: -1, leftY: 34 }),
    pose({ leftY: 12 }),
    pose(),
  ],
  nod: [
    pose(),
    pose({ topX: 10 }),
    pose({ topX: 27, rotationX: 2 }),
    pose({ topX: 11 }),
    pose({ topX: 29, rotationX: 2 }),
    pose({ topX: 12 }),
    pose({ topX: 4 }),
    pose(),
  ],
  cheer: [
    pose(),
    pose({ leftY: 24, rightY: -24, stageY: 0.52 }),
    pose({ leftY: 48, rightY: -48, stageY: 0.56 }),
    pose({ leftY: 68, rightY: -68, stageY: 0.62, rotationX: -2 }),
    pose({ leftY: 74, rightY: -74, stageY: 0.66, rotationX: -3 }),
    pose({ leftY: 52, rightY: -52, stageY: 0.58 }),
    pose({ leftY: 20, rightY: -20, stageY: 0.52 }),
    pose(),
  ],
  bow: [
    pose(),
    pose({ rotationX: 5, leftY: 10, rightY: -10 }),
    pose({ rotationX: 14, leftY: 24, rightY: -24, stageY: 0.44 }),
    pose({ rotationX: 25, leftY: 38, rightY: -38, stageY: 0.32 }),
    pose({ rotationX: 30, leftY: 42, rightY: -42, stageY: 0.28 }),
    pose({ rotationX: 18, leftY: 30, rightY: -30, stageY: 0.38 }),
    pose({ rotationX: 7, leftY: 12, rightY: -12, stageY: 0.47 }),
    pose(),
  ],
  thinking: [
    pose({ topX: 5, leftY: 10, rightY: -8, rotationZ: -1 }),
    pose({ topX: 8, leftY: 18, rightY: -10, rotationZ: -1 }),
    pose({ topX: 6, leftY: 30, rightY: -8 }),
    pose({ topX: 10, leftY: 16, rightY: -12, rotationZ: 1 }),
    pose({ topX: 6, leftY: 9, rightY: -28, rotationZ: 1 }),
    pose({ topX: 9, leftY: 12, rightY: -18 }),
    pose({ topX: 5, leftY: 22, rightY: -12, rotationZ: -1 }),
    pose({ topX: 6, leftY: 12, rightY: -10 }),
  ],
  waiting: [
    pose({ topX: 6, leftY: 20, rightY: -20, rotationX: 2 }),
    pose({ topX: 8, leftY: 24, rightY: -24, rotationX: 3, stageY: 0.52 }),
    pose({ topX: 10, leftY: 28, rightY: -28, rotationX: 4, stageY: 0.54 }),
    pose({ topX: 8, leftY: 25, rightY: -25, rotationX: 3, stageY: 0.52 }),
    pose({ topX: 6, leftY: 21, rightY: -21, rotationX: 2 }),
    pose({ topX: 8, leftY: 24, rightY: -24, rotationX: 3, stageY: 0.52 }),
    pose({ topX: 10, leftY: 27, rightY: -27, rotationX: 4, stageY: 0.54 }),
    pose({ topX: 7, leftY: 22, rightY: -22, rotationX: 2, stageY: 0.51 }),
  ],
  fold: [
    pose(),
    pose({ leftY: -28, rightY: 28, stageY: 0.43, scale: 1.06 }),
    pose({ leftY: -62, rightY: 62, bottomX: 18, backX: 8, topX: -8, stageY: 0.26, scale: 1.18 }),
    pose({
      leftY: -88,
      rightY: 88,
      bottomX: 52,
      backX: 34,
      topX: -24,
      stageY: -0.04,
      rotationX: 3,
      rotationY: -4,
      scale: 1.34,
    }),
    pose({
      leftY: -90,
      rightY: 90,
      bottomX: 82,
      backX: 72,
      topX: -48,
      stageY: -0.42,
      rotationX: 7,
      rotationY: -10,
      scale: 1.54,
    }),
    pose({
      leftY: -90,
      rightY: 90,
      bottomX: 90,
      backX: 90,
      topX: -74,
      stageY: -0.78,
      rotationX: 10,
      rotationY: -15,
      scale: 1.74,
    }),
    foldPose({ topX: -87, stageY: -1, rotationX: 12, rotationY: -18, scale: 1.88 }),
    foldPose(),
  ],
  sleep: [
    foldPose({ stageY: -1.02, rotationZ: 0 }),
    foldPose({ stageY: -1.06, rotationZ: 1.4 }),
    foldPose({ stageY: -1.08, rotationZ: 2.2 }),
    foldPose({ stageY: -1.07, rotationZ: 1.3 }),
    foldPose({ stageY: -1.04, rotationZ: 0 }),
    foldPose({ stageY: -1.06, rotationZ: -0.8 }),
    foldPose({ stageY: -1.05, rotationZ: 0 }),
    foldPose({ stageY: -1.04, rotationZ: 0 }),
  ],
  curious: [
    pose(),
    pose({ topX: 5, leftY: 14, rotationY: -2, rotationZ: -2 }),
    pose({ topX: 10, leftY: 30, rightY: -6, rotationY: -5, rotationZ: -4 }),
    pose({ topX: 14, leftY: 40, rightY: -8, rotationY: -7, rotationZ: -5 }),
    pose({ topX: 9, leftY: 22, rightY: -8, rotationY: -2, rotationZ: -2 }),
    pose({ topX: 7, leftY: 10, rightY: -18, rotationY: 3, rotationZ: 2 }),
    pose({ topX: 3, leftY: 5, rightY: -8, rotationZ: 1 }),
    pose(),
  ],
  flutter: [
    pose(),
    pose({ leftY: 42, rightY: -8, rotationZ: -1 }),
    pose({ leftY: 8, rightY: -42, rotationZ: 1 }),
    pose({ leftY: 50, rightY: -10, rotationZ: -1.5 }),
    pose({ leftY: 10, rightY: -50, rotationZ: 1.5 }),
    pose({ leftY: 38, rightY: -38, topX: 5, stageY: 0.54 }),
    pose({ leftY: 14, rightY: -14, topX: 2, stageY: 0.51 }),
    pose(),
  ],
  stretch: [
    pose(),
    pose({ topX: 6, leftY: 20, rightY: -20, stageY: 0.48 }),
    pose({ topX: 10, leftY: 38, rightY: -38, stageY: 0.45 }),
    pose({ topX: -10, leftY: 14, rightY: -14, stageY: 0.58, rotationX: -3 }),
    pose({ topX: -14, stageY: 0.64, rotationX: -4, scale: 1.02 }),
    pose({ topX: -6, leftY: 8, rightY: -8, stageY: 0.58, rotationX: -2 }),
    pose({ topX: -2, leftY: 3, rightY: -3, stageY: 0.53 }),
    pose(),
  ],
};

const frameCanvas = document.querySelector('#xiaobai-frame');
const renderer = new THREE.WebGLRenderer({
  canvas: frameCanvas,
  alpha: true,
  antialias: true,
  preserveDrawingBuffer: true,
  premultipliedAlpha: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(1);
renderer.setSize(CELL_WIDTH * RENDER_SCALE, CELL_HEIGHT * RENDER_SCALE, false);
renderer.setClearColor(0x000000, 0);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;

const scene = new THREE.Scene();
const camera = new THREE.OrthographicCamera(-2.4, 2.4, 2.6, -2.6, 0.1, 30);
camera.position.set(0, 0, 9);
camera.lookAt(0, 0, 0);
scene.add(new THREE.HemisphereLight(0xffffff, 0x8f9994, 2.1));
const keyLight = new THREE.DirectionalLight(0xffffff, 3.5);
keyLight.position.set(-3.5, 5.5, 7);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0xd9ebe5, 1.05);
fillLight.position.set(4, 0, 4);
scene.add(fillLight);

const paperMaterial = new THREE.MeshStandardMaterial({
  color: 0xf1f2f0,
  metalness: 0,
  roughness: 0.94,
});
const edgeMaterial = new THREE.LineBasicMaterial({
  color: 0xb8bfbb,
  opacity: 0.28,
  transparent: true,
  depthWrite: false,
});
const panelGeometry = new THREE.BoxGeometry(0.985, 0.985, 0.032);
const edgeGeometry = new THREE.EdgesGeometry(panelGeometry, 20);

function createPanel(name, localPosition) {
  const panel = new THREE.Group();
  panel.name = name;
  panel.position.copy(localPosition);

  const surface = new THREE.Mesh(panelGeometry, paperMaterial);
  surface.name = `${name}-surface`;
  panel.add(surface);

  const edges = new THREE.LineSegments(edgeGeometry, edgeMaterial);
  edges.name = `${name}-edges`;
  edges.renderOrder = 2;
  panel.add(edges);
  return panel;
}

const stage = new THREE.Group();
stage.name = 'Xiaobai';
const rig = new THREE.Group();
rig.name = 'cube-net-rig';
stage.add(rig);
scene.add(stage);

const front = createPanel('front-face', new THREE.Vector3(0, 0, 0));
rig.add(front);

const topPivot = new THREE.Group();
topPivot.name = 'top-hinge';
topPivot.position.set(0, 0.5, 0);
topPivot.add(createPanel('top-face', new THREE.Vector3(0, 0.5, 0)));
rig.add(topPivot);

const bottomPivot = new THREE.Group();
bottomPivot.name = 'bottom-hinge';
bottomPivot.position.set(0, -0.5, 0);
bottomPivot.add(createPanel('bottom-face', new THREE.Vector3(0, -0.5, 0)));
rig.add(bottomPivot);

const backPivot = new THREE.Group();
backPivot.name = 'back-hinge';
backPivot.position.set(0, -1, 0);
backPivot.add(createPanel('back-face', new THREE.Vector3(0, -0.5, 0)));
bottomPivot.add(backPivot);

const leftPivot = new THREE.Group();
leftPivot.name = 'left-hinge';
leftPivot.position.set(-0.5, 0, 0);
leftPivot.add(createPanel('left-face', new THREE.Vector3(-0.5, 0, 0)));
rig.add(leftPivot);

const rightPivot = new THREE.Group();
rightPivot.name = 'right-hinge';
rightPivot.position.set(0.5, 0, 0);
rightPivot.add(createPanel('right-face', new THREE.Vector3(0.5, 0, 0)));
rig.add(rightPivot);

stage.userData = {
  asset: 'Paperverse paper model Xiaobai',
  topology: 'six rigid square faces in a four-face vertical cube net',
  faceSize: 1,
  faceThickness: 0.032,
  foldAnglesDegrees: { top: -90, bottom: 90, back: 90, left: -90, right: 90 },
  unfoldPolicy: 'play the fold clip in reverse',
};

function applyPose(nextPose) {
  topPivot.rotation.set(degrees(nextPose.topX), 0, 0);
  bottomPivot.rotation.set(degrees(nextPose.bottomX), 0, 0);
  backPivot.rotation.set(degrees(nextPose.backX), 0, 0);
  leftPivot.rotation.set(0, degrees(nextPose.leftY), 0);
  rightPivot.rotation.set(0, degrees(nextPose.rightY), 0);
  stage.position.set(nextPose.stageX, nextPose.stageY, nextPose.stageZ);
  stage.rotation.set(
    degrees(nextPose.rotationX),
    degrees(nextPose.rotationY),
    degrees(nextPose.rotationZ),
    'XYZ',
  );
  stage.scale.setScalar(nextPose.scale);
  scene.updateMatrixWorld(true);
}

function renderPose(nextPose) {
  applyPose(nextPose);
  renderer.clear();
  renderer.render(scene, camera);
  renderer.getContext().finish();
}

function quaternionValues(poses, selectEuler) {
  const values = [];
  for (const nextPose of poses) {
    const euler = selectEuler(nextPose);
    const quaternion = new THREE.Quaternion().setFromEuler(euler);
    values.push(quaternion.x, quaternion.y, quaternion.z, quaternion.w);
  }
  return values;
}

function makeAnimationClips() {
  return motionSpecs.map((spec) => {
    const poses = posesByMotion[spec.id];
    let elapsed = 0;
    const times = spec.durations.map((duration, index) => {
      const time = elapsed / 1000;
      if (index < spec.durations.length - 1) elapsed += duration;
      return time;
    });
    const tracks = [
      new THREE.QuaternionKeyframeTrack(
        'top-hinge.quaternion',
        times,
        quaternionValues(poses, (nextPose) => new THREE.Euler(degrees(nextPose.topX), 0, 0)),
      ),
      new THREE.QuaternionKeyframeTrack(
        'bottom-hinge.quaternion',
        times,
        quaternionValues(poses, (nextPose) => new THREE.Euler(degrees(nextPose.bottomX), 0, 0)),
      ),
      new THREE.QuaternionKeyframeTrack(
        'back-hinge.quaternion',
        times,
        quaternionValues(poses, (nextPose) => new THREE.Euler(degrees(nextPose.backX), 0, 0)),
      ),
      new THREE.QuaternionKeyframeTrack(
        'left-hinge.quaternion',
        times,
        quaternionValues(poses, (nextPose) => new THREE.Euler(0, degrees(nextPose.leftY), 0)),
      ),
      new THREE.QuaternionKeyframeTrack(
        'right-hinge.quaternion',
        times,
        quaternionValues(poses, (nextPose) => new THREE.Euler(0, degrees(nextPose.rightY), 0)),
      ),
      new THREE.QuaternionKeyframeTrack(
        'Xiaobai.quaternion',
        times,
        quaternionValues(
          poses,
          (nextPose) =>
            new THREE.Euler(
              degrees(nextPose.rotationX),
              degrees(nextPose.rotationY),
              degrees(nextPose.rotationZ),
              'XYZ',
            ),
        ),
      ),
      new THREE.VectorKeyframeTrack(
        'Xiaobai.position',
        times,
        poses.flatMap((nextPose) => [nextPose.stageX, nextPose.stageY, nextPose.stageZ]),
      ),
      new THREE.VectorKeyframeTrack(
        'Xiaobai.scale',
        times,
        poses.flatMap((nextPose) => [nextPose.scale, nextPose.scale, nextPose.scale]),
      ),
    ];
    return new THREE.AnimationClip(spec.id, -1, tracks);
  });
}

function canvasBase64(canvas) {
  return canvas.toDataURL('image/png').split(',')[1];
}

function arrayBufferBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  const chunkSize = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + chunkSize));
  }
  return btoa(binary);
}

function drawChecker(context, x, y, width, height, square = 16) {
  context.fillStyle = '#f4f5f4';
  context.fillRect(x, y, width, height);
  context.fillStyle = '#dfe3e1';
  for (let row = 0; row < Math.ceil(height / square); row += 1) {
    for (let column = 0; column < Math.ceil(width / square); column += 1) {
      if ((row + column) % 2 === 1) {
        context.fillRect(
          x + column * square,
          y + row * square,
          Math.min(square, width - column * square),
          Math.min(square, height - row * square),
        );
      }
    }
  }
}

async function exportModel() {
  applyPose(basePose());
  const exporter = new GLTFExporter();
  const result = await exporter.parseAsync(stage, {
    animations: makeAnimationClips(),
    binary: true,
    onlyVisible: true,
  });
  await window.saveXiaobaiArtifact('xiaobai-rig.glb', arrayBufferBase64(result));
}

async function renderAssets({ emitFrames }) {
  const atlas = document.createElement('canvas');
  atlas.width = ATLAS_WIDTH;
  atlas.height = ATLAS_HEIGHT;
  const atlasContext = atlas.getContext('2d');
  atlasContext.clearRect(0, 0, atlas.width, atlas.height);
  atlasContext.imageSmoothingEnabled = true;
  atlasContext.imageSmoothingQuality = 'high';

  const frame = document.createElement('canvas');
  frame.width = CELL_WIDTH;
  frame.height = CELL_HEIGHT;
  const frameContext = frame.getContext('2d');
  frameContext.imageSmoothingEnabled = true;
  frameContext.imageSmoothingQuality = 'high';

  for (const spec of motionSpecs) {
    const poses = posesByMotion[spec.id];
    for (let column = 0; column < COLUMNS; column += 1) {
      renderPose(poses[column]);
      frameContext.clearRect(0, 0, CELL_WIDTH, CELL_HEIGHT);
      frameContext.drawImage(frameCanvas, 0, 0, CELL_WIDTH, CELL_HEIGHT);
      atlasContext.drawImage(frame, column * CELL_WIDTH, spec.row * CELL_HEIGHT);
      if (emitFrames) {
        await window.saveXiaobaiArtifact(
          `frames/${spec.id}/${String(column).padStart(2, '0')}.png`,
          canvasBase64(frame),
        );
      }
    }
  }

  await window.saveXiaobaiArtifact('spritesheet.png', canvasBase64(atlas));

  const labelHeight = 28;
  const contact = document.createElement('canvas');
  contact.width = ATLAS_WIDTH;
  contact.height = ROWS * (CELL_HEIGHT + labelHeight);
  const contactContext = contact.getContext('2d');
  contactContext.font = '15px sans-serif';
  contactContext.textBaseline = 'middle';
  for (const spec of motionSpecs) {
    const rowTop = spec.row * (CELL_HEIGHT + labelHeight);
    contactContext.fillStyle = '#202629';
    contactContext.fillRect(0, rowTop, contact.width, labelHeight);
    contactContext.fillStyle = '#ffffff';
    contactContext.fillText(`row ${spec.row}: ${spec.id}`, 8, rowTop + labelHeight / 2);
    contactContext.textAlign = 'right';
    contactContext.fillText('8 frames', contact.width - 8, rowTop + labelHeight / 2);
    contactContext.textAlign = 'left';
    for (let column = 0; column < COLUMNS; column += 1) {
      const x = column * CELL_WIDTH;
      const y = rowTop + labelHeight;
      drawChecker(contactContext, x, y, CELL_WIDTH, CELL_HEIGHT);
      contactContext.drawImage(
        atlas,
        x,
        spec.row * CELL_HEIGHT,
        CELL_WIDTH,
        CELL_HEIGHT,
        x,
        y,
        CELL_WIDTH,
        CELL_HEIGHT,
      );
      contactContext.strokeStyle = '#3fae78';
      contactContext.strokeRect(x + 0.5, y + 0.5, CELL_WIDTH - 1, CELL_HEIGHT - 1);
      contactContext.fillStyle = '#18201c';
      contactContext.fillText(String(column), x + 6, y + 14);
    }
  }
  await window.saveXiaobaiArtifact('contact-sheet.png', canvasBase64(contact));
  await exportModel();

  const manifest = {
    id: 'xiaobai',
    displayName: '纸模小白',
    description: '由立方体盒子的六个刚性纸面展开而成的 Paperverse 创作向导。',
    geometry: {
      columns: COLUMNS,
      rows: ROWS,
      cellWidth: CELL_WIDTH,
      cellHeight: CELL_HEIGHT,
      atlasWidth: ATLAS_WIDTH,
      atlasHeight: ATLAS_HEIGHT,
      baselineY: BASELINE_Y,
    },
    runtimeAsset: '/assets/animations/mascot/xiaobai/spritesheet.png',
    modelSource: 'assets-source/mascot/xiaobai/model/xiaobai-rig.glb',
    reverseMotions: { unfold: 'fold' },
    motions: motionSpecs.map((spec) => ({
      id: spec.id,
      row: spec.row,
      frames: COLUMNS,
      durationsMs: spec.durations,
      loop: spec.loop,
    })),
  };
  return {
    manifest,
    summary: {
      atlasWidth: ATLAS_WIDTH,
      atlasHeight: ATLAS_HEIGHT,
      motions: motionSpecs.length,
      framesPerMotion: COLUMNS,
    },
  };
}

window.renderXiaobaiAssets = renderAssets;
window.xiaobaiRendererReady = true;
