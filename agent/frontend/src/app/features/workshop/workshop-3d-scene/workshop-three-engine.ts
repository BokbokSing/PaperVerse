import {
  ACESFilmicToneMapping,
  Box3,
  BoxGeometry,
  BufferGeometry,
  CanvasTexture,
  CircleGeometry,
  CylinderGeometry,
  DirectionalLight,
  Group,
  HemisphereLight,
  IcosahedronGeometry,
  MathUtils,
  Material,
  Mesh,
  MeshStandardMaterial,
  Object3D,
  OrthographicCamera,
  PCFShadowMap,
  PCFSoftShadowMap,
  Raycaster,
  RepeatWrapping,
  Scene,
  SRGBColorSpace,
  Texture,
  Vector2,
  Vector3,
  WebGLRenderer,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { CSS2DObject, CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';

import type { AgentStatus, AgentTask } from '../../../core/models';
import {
  MAX_VISIBLE_WORKSHOP_AGENTS,
  WORKSHOP_ENTRY_POINT,
  WORKSHOP_FIXED_CHAIR_SLOTS,
  WORKSHOP_ZONE_WAYPOINTS,
  WorkshopAgentPlacement,
  WorkshopSceneLayoutAllocator,
  WorkshopScenePoint,
  WorkshopSceneSlot,
} from './workshop-scene-layout';

export type WorkshopThreeMode = 'embedded' | 'fullscreen';
export type WorkshopThreeLoadState = 'loading' | 'ready' | 'unavailable';
type WorkshopRenderProfile = 'hardware-enhanced' | 'software-adaptive';

export interface WorkshopThreeEngineOptions {
  readonly host: HTMLElement;
  readonly mode: WorkshopThreeMode;
  readonly modelUrl: string;
  readonly reducedMotion: boolean;
  readonly onAgentActivated: (agentId: string) => void;
  readonly onAgentHovered: (agentId: string | null) => void;
  readonly onLoadStateChange: (state: WorkshopThreeLoadState) => void;
}

interface ActorLabelParts {
  readonly root: HTMLButtonElement;
  readonly name: HTMLElement;
  readonly status: HTMLElement;
  readonly category: HTMLElement;
  readonly task: HTMLElement;
  readonly progress: HTMLElement;
  readonly capabilities: HTMLElement;
}

interface ActorParts {
  readonly root: Group;
  readonly bodyRoot: Group;
  readonly torso: Mesh;
  readonly head: Mesh;
  readonly accessory: Mesh;
  readonly leftArm: Group;
  readonly rightArm: Group;
  readonly leftLeg: Group;
  readonly rightLeg: Group;
  readonly ring: Mesh<CircleGeometry, MeshStandardMaterial>;
  readonly label: CSS2DObject;
  readonly labelParts: ActorLabelParts;
  readonly hitMeshes: readonly Mesh[];
}

interface ActorMotion {
  readonly points: readonly Vector3[];
  readonly startedAt: number;
  readonly duration: number;
  readonly delay: number;
  readonly removing: boolean;
}

interface AgentActor extends ActorParts {
  task: AgentTask;
  placement: WorkshopAgentPlacement;
  motion: ActorMotion | null;
  appearingAt: number | null;
}

const DEFAULT_CAMERA_POSITION = new Vector3(4.65, 3.35, 4.55);
const DEFAULT_CAMERA_TARGET = new Vector3(1.29, 0.25, 0.33);
const WHITE_MODEL = 0xf5f6f3;
const WHITE_FURNITURE = 0xeff1ed;
const WHITE_WALL = 0xf0f2f0;
const WHITE_FLOOR = 0xdde2df;
const CHARCOAL = 0x25322f;
const DOCUMENT_MINT = 0x72d5ab;
const MAKING_ORANGE = 0xe77b4f;
const WORKING_GREEN = 0x68dda0;
const WAITING_GREY = 0x8d9894;
const BLOCKED_ORANGE = 0xf09a65;
const SELECTED_YELLOW = 0xf4d46d;
const ACCENT_COLORS = [0x2b7461, 0x91d6b2, 0xe67c52, 0xe6bd62, 0xd98ca3] as const;
const FELT_BOARD = 0x3f5a52;
const FELT_FRAME = 0xd9d8d2;
const BACKDROP_TOP = '#171e22';
const BACKDROP_BOTTOM = '#2a3438';
const EMBEDDED_SHADOW_SIZE = 512;
const FULLSCREEN_SHADOW_SIZE = 1024;
const FULLSCREEN_AO_SCALE = 0.62;
const SOFTWARE_SHADOW_SIZE = 256;
const SOFTWARE_FRAME_INTERVAL_MS = 1000 / 12;

function detectsSoftwareRenderer(renderer: WebGLRenderer): boolean {
  const context = renderer.getContext();
  const debugInfo = context.getExtension('WEBGL_debug_renderer_info');
  const rendererParameter = debugInfo?.UNMASKED_RENDERER_WEBGL ?? context.RENDERER;
  const rendererName = String(context.getParameter(rendererParameter)).toLowerCase();
  return /swiftshader|llvmpipe|softpipe|software|mesa offscreen/.test(rendererName);
}

function isMesh(object: Object3D): object is Mesh {
  return Boolean((object as Mesh).isMesh);
}

function statusLabel(status: AgentStatus): string {
  const labels: Record<AgentStatus, string> = {
    waiting: '等待中',
    working: '工作中',
    complete: '已完成',
    blocked: '需处理',
  };
  return labels[status];
}

function categoryLabel(task: AgentTask): string {
  return task.category === 'document' ? '文书类 Agent' : '3D 制作类 Agent';
}

function pointVector(point: WorkshopScenePoint): Vector3 {
  return new Vector3(point.x, point.y, point.z);
}

function smoothstep(value: number): number {
  return value * value * (3 - 2 * value);
}

function shortestAngle(from: number, to: number): number {
  return from + Math.atan2(Math.sin(to - from), Math.cos(to - from));
}

function samplePath(points: readonly Vector3[], progress: number, target: Vector3): Vector3 {
  if (points.length === 0) {
    return target.set(0, 0, 0);
  }
  if (points.length === 1) {
    return target.copy(points[0]);
  }

  const lengths: number[] = [];
  let totalLength = 0;
  for (let index = 1; index < points.length; index += 1) {
    const length = points[index - 1].distanceTo(points[index]);
    lengths.push(length);
    totalLength += length;
  }
  if (totalLength <= Number.EPSILON) {
    return target.copy(points.at(-1) ?? points[0]);
  }

  let remaining = MathUtils.clamp(progress, 0, 1) * totalLength;
  for (let index = 0; index < lengths.length; index += 1) {
    const length = lengths[index];
    if (remaining <= length || index === lengths.length - 1) {
      const localProgress = length <= Number.EPSILON ? 1 : remaining / length;
      return target.lerpVectors(points[index], points[index + 1], localProgress);
    }
    remaining -= length;
  }
  return target.copy(points.at(-1) ?? points[0]);
}

export class WorkshopThreeEngine {
  private readonly scene = new Scene();
  private readonly camera = new OrthographicCamera();
  private readonly renderer: WebGLRenderer;
  private readonly renderProfile: WorkshopRenderProfile;
  private readonly renderOnDemand: boolean;
  private readonly reducedMotion: boolean;
  private readonly composer: EffectComposer | null;
  private readonly gtaoPass: GTAOPass | null;
  private readonly outputPass: OutputPass | null;
  private readonly labelRenderer = new CSS2DRenderer();
  private readonly controls: OrbitControls;
  private readonly allocator = new WorkshopSceneLayoutAllocator();
  private readonly actorsRoot = new Group();
  private readonly chairsRoot = new Group();
  private readonly actors = new Map<string, AgentActor>();
  private readonly chairs = new Map<string, Group>();
  private readonly outgoingActors = new Map<AgentActor, number>();
  private readonly hitMeshes: Mesh[] = [];
  private readonly raycaster = new Raycaster();
  private readonly pointer = new Vector2();
  private readonly samplePoint = new Vector3();
  private readonly previousSamplePoint = new Vector3();
  private readonly cameraTarget = DEFAULT_CAMERA_TARGET.clone();
  private readonly cameraGoalTarget = DEFAULT_CAMERA_TARGET.clone();
  private readonly baseCameraPosition = DEFAULT_CAMERA_POSITION.clone();
  private readonly ownedMaterials = new Set<Material>();
  private readonly ownedGeometries = new Set<BufferGeometry>();
  private readonly ownedTextures = new Set<Texture>();
  private readonly actorBodyMaterial = this.material(WHITE_MODEL, 0.88);
  private readonly actorDarkMaterial = this.material(CHARCOAL, 0.82);
  private readonly documentMaterial = this.material(DOCUMENT_MINT, 0.84);
  private readonly makingMaterial = this.material(MAKING_ORANGE, 0.84);
  private readonly chairMaterial = this.material(WHITE_FURNITURE, 0.92);
  private readonly headGeometry = this.geometry(new IcosahedronGeometry(0.038, 1));
  private readonly torsoGeometry = this.geometry(new CylinderGeometry(0.039, 0.049, 0.09, 8));
  private readonly limbGeometry = this.geometry(new CylinderGeometry(0.009, 0.011, 0.074, 6));
  private readonly accessoryGeometry = this.geometry(new BoxGeometry(0.04, 0.046, 0.008));
  private readonly chairSeatGeometry = this.geometry(new BoxGeometry(0.092, 0.018, 0.084));
  private readonly chairBackGeometry = this.geometry(new BoxGeometry(0.092, 0.1, 0.018));
  private readonly chairLegGeometry = this.geometry(new BoxGeometry(0.012, 0.07, 0.012));
  private readonly temporaryVector = new Vector3();
  private animationFrame: number | null = null;
  private elapsed = 0;
  private previousFrameTime = 0;
  private lastRenderCompletedAt = 0;
  private paused = false;
  private disposed = false;
  private initialized = false;
  private hasInitialSnapshot = false;
  private currentSessionId: string | null = null;
  private hoveredAgentId: string | null = null;
  private highlightedAgentId: string | null = null;
  private selectedAgentId: string | null = null;
  private pointerDown: Vector2 | null = null;
  private parallaxX = 0;
  private parallaxY = 0;
  private parallaxGoalX = 0;
  private parallaxGoalY = 0;
  private cameraGoalZoom = 1;

  constructor(private readonly options: WorkshopThreeEngineOptions) {
    this.scene.add(this.actorsRoot, this.chairsRoot);

    this.renderer = new WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: options.mode === 'fullscreen' ? 'high-performance' : 'low-power',
    });
    this.renderOnDemand = window.navigator.webdriver;
    this.reducedMotion = options.reducedMotion || this.renderOnDemand;
    // CI and other automated browsers commonly hide the renderer string, so webdriver is the
    // deterministic fallback when software WebGL cannot be identified by name.
    this.renderProfile =
      detectsSoftwareRenderer(this.renderer) || this.renderOnDemand
        ? 'software-adaptive'
        : 'hardware-enhanced';
    const usesSoftwareProfile = this.renderProfile === 'software-adaptive';
    this.renderer.domElement.className = 'workshop-3d__canvas';
    this.renderer.domElement.setAttribute('aria-hidden', 'true');
    this.renderer.domElement.dataset['visualStyle'] = 'arctic-dark';
    this.renderer.domElement.dataset['renderProfile'] = this.renderProfile;
    this.renderer.domElement.dataset['renderSchedule'] = this.renderOnDemand
      ? 'on-demand'
      : 'continuous';
    this.renderer.domElement.dataset['frameState'] = 'pending';
    this.renderer.domElement.dataset['shadowQuality'] = usesSoftwareProfile
      ? 'software-adaptive'
      : options.mode === 'fullscreen'
        ? 'high-with-ao'
        : 'adaptive';
    options.host.dataset['renderProfile'] = this.renderProfile;
    options.host.dataset['renderSchedule'] = this.renderer.domElement.dataset['renderSchedule'];
    options.host.dataset['shadowQuality'] = this.renderer.domElement.dataset['shadowQuality'];
    this.renderer.outputColorSpace = SRGBColorSpace;
    this.renderer.toneMapping = ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.02;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = usesSoftwareProfile ? PCFShadowMap : PCFSoftShadowMap;
    this.renderer.setPixelRatio(
      Math.min(
        window.devicePixelRatio || 1,
        usesSoftwareProfile ? 0.8 : options.mode === 'fullscreen' ? 1.35 : 1.1,
      ),
    );
    this.scene.background = this.createBackdropTexture();

    if (options.mode === 'fullscreen' && !usesSoftwareProfile) {
      this.composer = new EffectComposer(this.renderer);
      this.composer.addPass(new RenderPass(this.scene, this.camera));
      this.gtaoPass = new GTAOPass(this.scene, this.camera);
      this.gtaoPass.blendIntensity = 0.42;
      this.gtaoPass.updateGtaoMaterial({
        radius: 0.18,
        distanceExponent: 1.35,
        thickness: 0.75,
        distanceFallOff: 1,
        scale: 0.88,
        samples: 8,
        screenSpaceRadius: false,
      });
      this.gtaoPass.updatePdMaterial({
        lumaPhi: 8,
        depthPhi: 2.2,
        normalPhi: 3,
        radius: 6,
        radiusExponent: 2,
        rings: 2,
        samples: 8,
      });
      this.composer.addPass(this.gtaoPass);
      this.outputPass = new OutputPass();
      this.composer.addPass(this.outputPass);
    } else {
      this.composer = null;
      this.gtaoPass = null;
      this.outputPass = null;
    }

    this.labelRenderer.domElement.className = 'workshop-3d__labels';
    this.labelRenderer.domElement.setAttribute('aria-hidden', 'true');
    options.host.append(this.renderer.domElement, this.labelRenderer.domElement);

    this.camera.position.copy(this.baseCameraPosition);
    this.camera.zoom = 1;
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enabled = options.mode === 'fullscreen';
    this.controls.enableDamping = !this.reducedMotion;
    this.controls.dampingFactor = 0.08;
    this.controls.enablePan = false;
    this.controls.minZoom = 0.82;
    this.controls.maxZoom = 2.15;
    this.controls.minPolarAngle = 0.55;
    this.controls.maxPolarAngle = 1.14;
    this.controls.minAzimuthAngle = 0.16;
    this.controls.maxAzimuthAngle = 1.4;
    this.controls.target.copy(this.cameraTarget);
    this.controls.addEventListener('start', this.handleControlStart);
    this.controls.addEventListener('change', this.handleControlChange);

    this.renderer.domElement.addEventListener('pointerdown', this.handlePointerDown);
    this.renderer.domElement.addEventListener('pointermove', this.handlePointerMove);
    this.renderer.domElement.addEventListener('pointerup', this.handlePointerUp);
    this.renderer.domElement.addEventListener('pointerleave', this.handlePointerLeave);
  }

  async initialize(sessionId: string, tasks: readonly AgentTask[]): Promise<void> {
    this.options.onLoadStateChange('loading');
    this.addLights();
    try {
      const gltf = await new GLTFLoader().loadAsync(this.options.modelUrl);
      if (this.disposed) {
        return;
      }
      this.prepareWorkshopModel(gltf.scene);
      this.scene.add(gltf.scene);
      this.initialized = true;
      this.updateAgents(sessionId, tasks);
      this.options.onLoadStateChange('ready');
      this.start();
    } catch (error) {
      this.options.onLoadStateChange('unavailable');
      throw error;
    }
  }

  updateAgents(sessionId: string, tasks: readonly AgentTask[]): void {
    if (!this.initialized) {
      return;
    }
    if (this.currentSessionId !== sessionId) {
      if (this.currentSessionId === null || this.reducedMotion) {
        this.clearActors();
      } else {
        this.transitionActorsOut();
      }
      this.allocator.clear();
      this.hasInitialSnapshot = false;
      this.currentSessionId = sessionId;
    }

    const visibleTasks = tasks.slice(0, MAX_VISIBLE_WORKSHOP_AGENTS);
    const visibleIds = new Set(visibleTasks.map((task) => task.id));
    const immediatelyRemovedAgentIds: string[] = [];
    for (const actor of this.actors.values()) {
      if (!visibleIds.has(actor.task.id) && !actor.motion?.removing) {
        actor.motion = this.createMotion(
          actor.root.position,
          WORKSHOP_ENTRY_POINT,
          actor.placement.zone,
          true,
          0,
        );
        if (!actor.motion) {
          immediatelyRemovedAgentIds.push(actor.task.id);
        }
      }
    }
    immediatelyRemovedAgentIds.forEach((agentId) => this.removeActor(agentId));

    const placements = this.allocator.update(sessionId, visibleTasks);
    const placementsById = new Map(placements.map((placement) => [placement.agentId, placement]));
    visibleTasks.forEach((task, index) => {
      const placement = placementsById.get(task.id);
      if (!placement) {
        return;
      }
      const existing = this.actors.get(task.id);
      if (!existing) {
        const actor = this.createActor(task, placement);
        const initialPosition = this.hasInitialSnapshot
          ? pointVector(WORKSHOP_ENTRY_POINT)
          : pointVector(placement.position);
        actor.root.position.copy(initialPosition);
        actor.root.rotation.y = placement.rotationY;
        actor.root.scale.setScalar(this.reducedMotion ? 1 : 0.001);
        actor.appearingAt = this.reducedMotion ? null : this.elapsed + index * 0.08;
        if (this.hasInitialSnapshot) {
          actor.motion = this.createMotion(
            initialPosition,
            placement.position,
            placement.zone,
            false,
            index * 0.12,
          );
          if (!actor.motion) {
            actor.root.position.copy(pointVector(placement.position));
          }
        }
        this.actors.set(task.id, actor);
        this.actorsRoot.add(actor.root);
        this.hitMeshes.push(...actor.hitMeshes);
      } else {
        if (existing.motion?.removing) {
          existing.motion = null;
          existing.root.scale.setScalar(1);
          existing.labelParts.root.style.removeProperty('opacity');
        }
        if (existing.task.category !== task.category) {
          existing.accessory.material =
            task.category === 'document' ? this.documentMaterial : this.makingMaterial;
          existing.accessory.position.y = task.category === 'document' ? 0.15 : 0.143;
          existing.accessory.scale.set(
            task.category === 'document' ? 0.45 : 1,
            task.category === 'document' ? 1 : 1.25,
            1,
          );
        }
        existing.task = task;
        const moved = existing.placement.id !== placement.id;
        existing.placement = placement;
        if (moved) {
          existing.motion = this.createMotion(
            existing.root.position,
            placement.position,
            placement.zone,
            false,
            index * 0.1,
          );
          if (!existing.motion) {
            existing.root.position.copy(pointVector(placement.position));
            existing.root.rotation.y = placement.rotationY;
          }
        }
        this.updateActorLabel(existing);
      }
    });
    this.syncChairs(placements);
    this.hasInitialSnapshot = true;
    this.refreshActorPresentation();
    this.requestRender();
  }

  setPaused(paused: boolean): void {
    this.paused = paused;
    if (paused) {
      this.stop();
    } else if (this.initialized) {
      this.start();
    }
  }

  setHighlightedAgent(agentId: string | null): void {
    this.highlightedAgentId = agentId;
    this.refreshActorPresentation();
    this.requestRender();
  }

  setSelectedAgent(agentId: string | null, focus = true): void {
    this.selectedAgentId = agentId;
    this.refreshActorPresentation();
    if (agentId && focus) {
      const actor = this.actors.get(agentId);
      if (actor) {
        this.cameraGoalTarget.set(
          actor.placement.position.x,
          Math.max(0.12, actor.placement.position.y + 0.13),
          actor.placement.position.z,
        );
        this.cameraGoalZoom = this.options.mode === 'fullscreen' ? 1.5 : 1.15;
      }
    } else if (!agentId) {
      this.resetView();
    }
    this.requestRender();
  }

  resetView(): void {
    this.selectedAgentId = null;
    this.cameraGoalTarget.copy(DEFAULT_CAMERA_TARGET);
    this.cameraGoalZoom = 1;
    this.refreshActorPresentation();
    this.requestRender();
  }

  resize(width: number, height: number): void {
    if (width <= 0 || height <= 0) {
      return;
    }
    const aspect = width / height;
    const frustumHeight = this.options.mode === 'fullscreen' ? 2.72 : 3.3;
    this.camera.left = (-frustumHeight * aspect) / 2;
    this.camera.right = (frustumHeight * aspect) / 2;
    this.camera.top = frustumHeight / 2;
    this.camera.bottom = -frustumHeight / 2;
    this.camera.near = 0.05;
    this.camera.far = 30;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
    this.composer?.setSize(width, height);
    if (this.gtaoPass) {
      const aoPixelRatio = this.renderer.getPixelRatio() * FULLSCREEN_AO_SCALE;
      this.gtaoPass.setSize(
        Math.max(1, Math.floor(width * aoPixelRatio)),
        Math.max(1, Math.floor(height * aoPixelRatio)),
      );
    }
    this.labelRenderer.setSize(width, height);
    this.renderOnce();
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.stop();
    this.controls.removeEventListener('start', this.handleControlStart);
    this.controls.removeEventListener('change', this.handleControlChange);
    this.controls.dispose();
    this.renderer.domElement.removeEventListener('pointerdown', this.handlePointerDown);
    this.renderer.domElement.removeEventListener('pointermove', this.handlePointerMove);
    this.renderer.domElement.removeEventListener('pointerup', this.handlePointerUp);
    this.renderer.domElement.removeEventListener('pointerleave', this.handlePointerLeave);
    this.clearActors();
    this.scene.traverse((object) => {
      if (!isMesh(object)) {
        return;
      }
      this.ownedGeometries.add(object.geometry);
      const materials = Array.isArray(object.material) ? object.material : [object.material];
      materials.forEach((material) => this.ownedMaterials.add(material));
    });
    this.ownedGeometries.forEach((geometry) => geometry.dispose());
    this.ownedMaterials.forEach((material) => material.dispose());
    this.ownedTextures.forEach((texture) => texture.dispose());
    this.outputPass?.dispose();
    this.gtaoPass?.dispose();
    this.composer?.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
    this.labelRenderer.domElement.remove();
  }

  private addLights(): void {
    const hemisphere = new HemisphereLight(0xf4f7f5, 0x4c5854, 1.15);
    const key = new DirectionalLight(0xfffbf4, 2.65);
    key.position.set(4.5, 6.4, 4.9);
    key.target.position.copy(DEFAULT_CAMERA_TARGET);
    key.castShadow = true;
    const shadowSize =
      this.renderProfile === 'software-adaptive'
        ? SOFTWARE_SHADOW_SIZE
        : this.options.mode === 'fullscreen'
          ? FULLSCREEN_SHADOW_SIZE
          : EMBEDDED_SHADOW_SIZE;
    key.shadow.mapSize.set(shadowSize, shadowSize);
    key.shadow.camera.left = -3.3;
    key.shadow.camera.right = 3.3;
    key.shadow.camera.top = 3.1;
    key.shadow.camera.bottom = -3.1;
    key.shadow.camera.near = 0.4;
    key.shadow.camera.far = 14;
    key.shadow.bias = -0.00025;
    key.shadow.normalBias = 0.018;
    key.shadow.radius =
      this.renderProfile === 'software-adaptive'
        ? 1.5
        : this.options.mode === 'fullscreen'
          ? 3.5
          : 2.4;

    const fill = new DirectionalLight(0xc8dcda, 0.48);
    fill.position.set(-3.2, 3.4, 1.2);
    fill.target.position.copy(DEFAULT_CAMERA_TARGET);
    this.scene.add(hemisphere, key, key.target, fill, fill.target);
  }

  private prepareWorkshopModel(root: Group): void {
    root.updateMatrixWorld(true);
    const { board, floor } = this.findWorkshopShellParts(root);
    const boardMeshes = this.collectMeshes(board);
    const floorMeshes = this.collectMeshes(floor);
    const wallMaterial = this.material(WHITE_WALL, 0.96);
    const floorMaterial = this.material(WHITE_FLOOR, 0.94);
    const furnitureMaterial = this.material(WHITE_FURNITURE, 0.9);
    const computerMaterial = this.material(CHARCOAL, 0.76, 0.05);
    const accentMaterials = ACCENT_COLORS.map((color) => this.material(color, 0.86));
    let feltMaterial: MeshStandardMaterial | null = null;
    if (board) {
      const { colorMap, bumpMap } = this.createFeltTextures();
      feltMaterial = this.material(0xffffff, 1);
      feltMaterial.map = colorMap;
      feltMaterial.bumpMap = bumpMap;
      feltMaterial.bumpScale = 0.0022;
      feltMaterial.needsUpdate = true;
    }
    const sourceMaterials = new Set<Material>();
    let accentIndex = 0;

    root.traverse((object) => {
      if (!isMesh(object)) {
        return;
      }
      const materials = Array.isArray(object.material) ? object.material : [object.material];
      materials.forEach((material) => sourceMaterials.add(material));
      const ancestorNames: string[] = [];
      let ancestor: Object3D | null = object;
      while (ancestor) {
        if (ancestor.name) {
          ancestorNames.push(ancestor.name.toLowerCase());
        }
        ancestor = ancestor.parent;
      }
      if (boardMeshes.has(object) && feltMaterial) {
        object.material = feltMaterial;
        object.userData['workshopPart'] = 'felt-board';
      } else if (ancestorNames.includes('decoration')) {
        object.material = accentMaterials[accentIndex % accentMaterials.length];
        accentIndex += 1;
      } else if (ancestorNames.includes('computer')) {
        object.material = computerMaterial;
      } else if (ancestorNames.includes('furnitures')) {
        object.material = furnitureMaterial;
      } else if (floorMeshes.has(object)) {
        object.material = floorMaterial;
        object.userData['workshopPart'] = 'floor';
      } else {
        object.material = wallMaterial;
      }
      object.castShadow = !floorMeshes.has(object);
      object.receiveShadow = true;
    });
    sourceMaterials.forEach((material) => material.dispose());
    if (board) {
      this.addFeltBoardFrame(new Box3().setFromObject(board));
    }
  }

  private findWorkshopShellParts(root: Group): {
    readonly board: Object3D | null;
    readonly floor: Object3D | null;
  } {
    const workshop = root.getObjectByName('Workshop') ?? root;
    let namedBoard: Object3D | null = null;
    workshop.traverse((object) => {
      if (
        !namedBoard &&
        /(?:felt|pin|notice|black)[-_\s]?board/i.test(object.name.replaceAll('.', ' '))
      ) {
        namedBoard = object;
      }
    });

    const candidates = workshop.children.map((object) => {
      const bounds = new Box3().setFromObject(object);
      return { object, bounds, size: bounds.getSize(new Vector3()) };
    });
    const board =
      namedBoard ??
      candidates.find(
        ({ bounds, size }) =>
          bounds.min.y > 0.08 &&
          size.x > 1 &&
          size.y > 0.3 &&
          size.z < Math.min(size.x, size.y) * 0.08,
      )?.object ??
      null;
    const floor =
      candidates.find(({ size }) => size.y < 0.08 && size.x > 1 && size.z > 1)?.object ?? null;
    return { board, floor };
  }

  private collectMeshes(root: Object3D | null): Set<Mesh> {
    const meshes = new Set<Mesh>();
    root?.traverse((object) => {
      if (isMesh(object)) {
        meshes.add(object);
      }
    });
    return meshes;
  }

  private addFeltBoardFrame(bounds: Box3): void {
    if (bounds.isEmpty()) {
      return;
    }
    const size = bounds.getSize(new Vector3());
    const center = bounds.getCenter(new Vector3());
    const frameWidth = MathUtils.clamp(Math.min(size.x, size.y) * 0.035, 0.018, 0.028);
    const frameDepth = 0.022;
    const frameZ = bounds.max.z + frameDepth / 2 + 0.003;
    const horizontalGeometry = this.geometry(
      new BoxGeometry(size.x + frameWidth * 2, frameWidth, frameDepth),
    );
    const verticalGeometry = this.geometry(new BoxGeometry(frameWidth, size.y, frameDepth));
    const frameMaterial = this.material(FELT_FRAME, 0.82);
    const frame = new Group();
    frame.name = 'felt-board-frame';

    for (const y of [bounds.min.y - frameWidth / 2, bounds.max.y + frameWidth / 2]) {
      const rail = new Mesh(horizontalGeometry, frameMaterial);
      rail.position.set(center.x, y, frameZ);
      frame.add(rail);
    }
    for (const x of [bounds.min.x - frameWidth / 2, bounds.max.x + frameWidth / 2]) {
      const rail = new Mesh(verticalGeometry, frameMaterial);
      rail.position.set(x, center.y, frameZ);
      frame.add(rail);
    }
    frame.traverse((object) => {
      if (isMesh(object)) {
        object.castShadow = true;
        object.receiveShadow = true;
      }
    });
    this.scene.add(frame);
  }

  private createBackdropTexture(): CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 256;
    const context = canvas.getContext('2d');
    if (!context) {
      throw new Error('Canvas 2D context is unavailable for the workshop backdrop.');
    }
    const gradient = context.createLinearGradient(0, 0, 0, canvas.height);
    gradient.addColorStop(0, BACKDROP_TOP);
    gradient.addColorStop(1, BACKDROP_BOTTOM);
    context.fillStyle = gradient;
    context.fillRect(0, 0, canvas.width, canvas.height);
    const centerLift = context.createRadialGradient(128, 142, 12, 128, 142, 168);
    centerLift.addColorStop(0, 'rgb(95 109 113 / 10%)');
    centerLift.addColorStop(1, 'rgb(95 109 113 / 0%)');
    context.fillStyle = centerLift;
    context.fillRect(0, 0, canvas.width, canvas.height);

    const texture = new CanvasTexture(canvas);
    texture.colorSpace = SRGBColorSpace;
    texture.generateMipmaps = false;
    this.ownedTextures.add(texture);
    return texture;
  }

  private createFeltTextures(): {
    readonly colorMap: CanvasTexture;
    readonly bumpMap: CanvasTexture;
  } {
    const colorCanvas = document.createElement('canvas');
    const bumpCanvas = document.createElement('canvas');
    colorCanvas.width = bumpCanvas.width = 192;
    colorCanvas.height = bumpCanvas.height = 192;
    const colorContext = colorCanvas.getContext('2d');
    const bumpContext = bumpCanvas.getContext('2d');
    if (!colorContext || !bumpContext) {
      throw new Error('Canvas 2D context is unavailable for the felt-board material.');
    }
    colorContext.fillStyle = `#${FELT_BOARD.toString(16).padStart(6, '0')}`;
    colorContext.fillRect(0, 0, colorCanvas.width, colorCanvas.height);
    bumpContext.fillStyle = '#808080';
    bumpContext.fillRect(0, 0, bumpCanvas.width, bumpCanvas.height);

    let seed = 0x50415632;
    const random = (): number => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 0x100000000;
    };
    for (let index = 0; index < 1600; index += 1) {
      const x = random() * colorCanvas.width;
      const y = random() * colorCanvas.height;
      const length = 1.5 + random() * 4.5;
      const angle = (random() - 0.5) * 0.42;
      const lightFiber = random() > 0.48;
      colorContext.strokeStyle = lightFiber ? 'rgb(255 255 255 / 3.8%)' : 'rgb(0 0 0 / 3.2%)';
      bumpContext.strokeStyle = lightFiber ? '#8a8a8a' : '#767676';
      colorContext.lineWidth = bumpContext.lineWidth = 0.55 + random() * 0.65;
      for (const context of [colorContext, bumpContext]) {
        context.beginPath();
        context.moveTo(x, y);
        context.lineTo(x + Math.cos(angle) * length, y + Math.sin(angle) * length);
        context.stroke();
      }
    }

    const colorMap = new CanvasTexture(colorCanvas);
    colorMap.colorSpace = SRGBColorSpace;
    const bumpMap = new CanvasTexture(bumpCanvas);
    for (const texture of [colorMap, bumpMap]) {
      texture.wrapS = RepeatWrapping;
      texture.wrapT = RepeatWrapping;
      texture.repeat.set(6, 2);
      texture.anisotropy = Math.min(4, this.renderer.capabilities.getMaxAnisotropy());
      this.ownedTextures.add(texture);
    }
    return { colorMap, bumpMap };
  }

  private createActor(task: AgentTask, placement: WorkshopAgentPlacement): AgentActor {
    const root = new Group();
    root.name = `agent-${task.id}`;
    const bodyRoot = new Group();
    root.add(bodyRoot);

    const torso = new Mesh(this.torsoGeometry, this.actorBodyMaterial);
    torso.position.y = 0.145;
    bodyRoot.add(torso);

    const head = new Mesh(this.headGeometry, this.actorBodyMaterial);
    head.position.y = 0.226;
    bodyRoot.add(head);

    const leftArm = this.createLimb(-0.052, 0.18, bodyRoot);
    const rightArm = this.createLimb(0.052, 0.18, bodyRoot);
    const leftLeg = this.createLimb(-0.021, 0.09, bodyRoot);
    const rightLeg = this.createLimb(0.021, 0.09, bodyRoot);

    const accessoryMaterial =
      task.category === 'document' ? this.documentMaterial : this.makingMaterial;
    const accessory = new Mesh(this.accessoryGeometry, accessoryMaterial);
    accessory.position.set(0, task.category === 'document' ? 0.15 : 0.143, 0.043);
    accessory.scale.set(
      task.category === 'document' ? 0.45 : 1,
      task.category === 'document' ? 1 : 1.25,
      1,
    );
    bodyRoot.add(accessory);

    const ringMaterial = this.material(WAITING_GREY, 0.7, 0, true);
    ringMaterial.transparent = true;
    ringMaterial.opacity = 0.48;
    const ring = new Mesh(this.geometry(new CircleGeometry(0.068, 24)), ringMaterial);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = 0.003;
    root.add(ring);

    const labelParts = this.createAgentLabel(task);
    const label = new CSS2DObject(labelParts.root);
    label.position.set(0, 0.31, 0);
    root.add(label);

    const hitMeshes: Mesh[] = [];
    bodyRoot.traverse((object) => {
      if (isMesh(object)) {
        object.castShadow = true;
        object.receiveShadow = true;
        object.userData['agentId'] = task.id;
        hitMeshes.push(object);
      }
    });

    const actor: AgentActor = {
      root,
      bodyRoot,
      torso,
      head,
      accessory,
      leftArm,
      rightArm,
      leftLeg,
      rightLeg,
      ring,
      label,
      labelParts,
      hitMeshes,
      task,
      placement,
      motion: null,
      appearingAt: null,
    };
    this.updateActorLabel(actor);
    return actor;
  }

  private createLimb(x: number, y: number, parent: Group): Group {
    const pivot = new Group();
    pivot.position.set(x, y, 0);
    const limb = new Mesh(this.limbGeometry, this.actorBodyMaterial);
    limb.position.y = -0.037;
    pivot.add(limb);
    parent.add(pivot);
    return pivot;
  }

  private createAgentLabel(task: AgentTask): ActorLabelParts {
    const root = document.createElement('button');
    root.type = 'button';
    root.tabIndex = -1;
    root.className = 'pv-workshop-agent-label';
    root.dataset['sceneAgentLabel'] = task.id;
    root.setAttribute('aria-hidden', 'true');
    root.setAttribute(
      'aria-label',
      `${task.name}，${statusLabel(task.status)}，${task.currentTask}`,
    );

    const compact = document.createElement('span');
    compact.className = 'pv-workshop-agent-label__compact';
    const dot = document.createElement('i');
    dot.setAttribute('aria-hidden', 'true');
    const name = document.createElement('strong');
    const status = document.createElement('em');
    compact.append(dot, name, status);

    const detail = document.createElement('span');
    detail.className = 'pv-workshop-agent-label__detail';
    const category = document.createElement('span');
    category.className = 'pv-workshop-agent-label__category';
    const currentTask = document.createElement('span');
    currentTask.className = 'pv-workshop-agent-label__task';
    const progress = document.createElement('span');
    progress.className = 'pv-workshop-agent-label__progress';
    const capabilities = document.createElement('span');
    capabilities.className = 'pv-workshop-agent-label__capabilities';
    detail.append(category, currentTask, progress, capabilities);
    root.append(compact, detail);

    root.addEventListener('pointerenter', () => this.setHoveredAgent(task.id, true));
    root.addEventListener('pointerleave', () => this.setHoveredAgent(null, true));
    root.addEventListener('focus', () => this.setHoveredAgent(task.id, true));
    root.addEventListener('blur', () => this.setHoveredAgent(null, true));
    root.addEventListener('click', () => this.options.onAgentActivated(task.id));

    return { root, name, status, category, task: currentTask, progress, capabilities };
  }

  private updateActorLabel(actor: AgentActor): void {
    const task = actor.task;
    actor.labelParts.root.dataset['status'] = task.status;
    actor.labelParts.root.setAttribute(
      'aria-label',
      `${task.name}，${statusLabel(task.status)}，${task.currentTask}`,
    );
    actor.labelParts.name.textContent = task.name;
    actor.labelParts.status.textContent = statusLabel(task.status);
    actor.labelParts.category.textContent = categoryLabel(task);
    actor.labelParts.task.textContent = task.currentTask;
    actor.labelParts.progress.textContent = `进度 ${Math.round(task.progress)}%`;
    actor.labelParts.capabilities.textContent = task.capabilities.length
      ? `能力 ${task.capabilities.join(' · ')}`
      : '能力 待后端接入';
  }

  private createChair(slotItem: WorkshopSceneSlot): Group {
    const chair = new Group();
    chair.name = `chair-${slotItem.id}`;
    chair.position.copy(pointVector(slotItem.position));
    chair.rotation.y = slotItem.rotationY;

    const seat = new Mesh(this.chairSeatGeometry, this.chairMaterial);
    seat.position.y = 0.076;
    const back = new Mesh(this.chairBackGeometry, this.chairMaterial);
    back.position.set(0, 0.13, -0.044);
    chair.add(seat, back);

    for (const x of [-0.034, 0.034]) {
      for (const z of [-0.03, 0.03]) {
        const leg = new Mesh(this.chairLegGeometry, this.chairMaterial);
        leg.position.set(x, 0.035, z);
        chair.add(leg);
      }
    }
    chair.traverse((object) => {
      if (isMesh(object)) {
        object.castShadow = true;
        object.receiveShadow = true;
      }
    });
    return chair;
  }

  private syncChairs(placements: readonly WorkshopAgentPlacement[]): void {
    const desiredSlots = new Map<string, WorkshopSceneSlot>();
    WORKSHOP_FIXED_CHAIR_SLOTS.forEach((slotItem) => desiredSlots.set(slotItem.id, slotItem));
    placements
      .filter((placement) => placement.pose === 'sit')
      .forEach((placement) => desiredSlots.set(placement.id, placement));

    for (const [slotId, chair] of this.chairs) {
      if (
        !desiredSlots.has(slotId) &&
        !WORKSHOP_FIXED_CHAIR_SLOTS.some((item) => item.id === slotId)
      ) {
        chair.removeFromParent();
        this.chairs.delete(slotId);
      }
    }
    for (const [slotId, slotItem] of desiredSlots) {
      if (!this.chairs.has(slotId)) {
        const chair = this.createChair(slotItem);
        this.chairs.set(slotId, chair);
        this.chairsRoot.add(chair);
      }
    }
  }

  private createMotion(
    from: Vector3,
    target: WorkshopScenePoint,
    zone: WorkshopAgentPlacement['zone'],
    removing: boolean,
    delay: number,
  ): ActorMotion | null {
    const targetVector = pointVector(target);
    if (this.reducedMotion || from.distanceTo(targetVector) < 0.025) {
      return null;
    }
    const waypoint = removing
      ? new Vector3(2.55, 0.01, 1.12)
      : pointVector(WORKSHOP_ZONE_WAYPOINTS[zone]);
    const points = [from.clone()];
    if (from.distanceTo(waypoint) > 0.18 && targetVector.distanceTo(waypoint) > 0.18) {
      points.push(waypoint);
    }
    points.push(targetVector);
    const distance = points.slice(1).reduce((total, point, index) => {
      return total + point.distanceTo(points[index]);
    }, 0);
    return {
      points,
      startedAt: this.elapsed,
      duration: MathUtils.clamp(distance / 0.68, 0.65, 3.8),
      delay,
      removing,
    };
  }

  private animateActor(actor: AgentActor, delta: number): boolean {
    const time = this.elapsed;
    const appearingProgress = actor.appearingAt === null ? 1 : (time - actor.appearingAt) / 0.28;
    if (appearingProgress >= 1) {
      actor.appearingAt = null;
      if (!actor.motion?.removing) {
        actor.root.scale.setScalar(1);
      }
    } else if (appearingProgress >= 0) {
      actor.root.scale.setScalar(Math.max(0.001, smoothstep(appearingProgress)));
    }

    let walking = false;
    if (actor.motion) {
      const motion = actor.motion;
      const motionProgress = (time - motion.startedAt - motion.delay) / motion.duration;
      if (motionProgress >= 0) {
        const eased = smoothstep(MathUtils.clamp(motionProgress, 0, 1));
        this.previousSamplePoint.copy(actor.root.position);
        samplePath(motion.points, eased, this.samplePoint);
        actor.root.position.copy(this.samplePoint);
        this.temporaryVector.subVectors(this.samplePoint, this.previousSamplePoint);
        if (this.temporaryVector.lengthSq() > 0.000001) {
          const facing = Math.atan2(this.temporaryVector.x, this.temporaryVector.z);
          actor.root.rotation.y = MathUtils.lerp(
            actor.root.rotation.y,
            shortestAngle(actor.root.rotation.y, facing),
            Math.min(1, delta * 10),
          );
        }
        walking = motionProgress < 1;
        if (motion.removing) {
          const fadeProgress = MathUtils.clamp((motionProgress - 0.68) / 0.32, 0, 1);
          const opacity = 1 - smoothstep(fadeProgress);
          actor.root.scale.setScalar(Math.max(0.001, opacity));
          actor.labelParts.root.style.opacity = `${opacity}`;
        }
        if (motionProgress >= 1) {
          actor.motion = null;
          if (motion.removing) {
            return true;
          }
          actor.root.position.copy(pointVector(actor.placement.position));
        }
      }
    }

    if (!walking) {
      actor.root.rotation.y = MathUtils.lerp(
        actor.root.rotation.y,
        shortestAngle(actor.root.rotation.y, actor.placement.rotationY),
        Math.min(1, delta * 8),
      );
    }
    this.applyPose(actor, walking);
    return false;
  }

  private applyPose(actor: AgentActor, walking: boolean): void {
    const wave = Math.sin(this.elapsed * 7.5 + actor.task.id.length);
    actor.bodyRoot.position.y = 0;
    actor.bodyRoot.rotation.set(0, 0, 0);
    actor.head.rotation.set(0, 0, 0);
    actor.leftArm.rotation.set(0, 0, 0.08);
    actor.rightArm.rotation.set(0, 0, -0.08);
    actor.leftLeg.rotation.set(0, 0, 0);
    actor.rightLeg.rotation.set(0, 0, 0);

    if (this.reducedMotion) {
      if (actor.placement.pose === 'sit') {
        actor.leftLeg.rotation.x = -1.05;
        actor.rightLeg.rotation.x = -1.05;
      }
      return;
    }
    if (walking) {
      actor.leftLeg.rotation.x = wave * 0.65;
      actor.rightLeg.rotation.x = -wave * 0.65;
      actor.leftArm.rotation.x = -wave * 0.55;
      actor.rightArm.rotation.x = wave * 0.55;
      actor.bodyRoot.position.y = Math.abs(wave) * 0.006;
      return;
    }

    if (actor.placement.pose === 'sit') {
      actor.leftLeg.rotation.x = -1.05;
      actor.rightLeg.rotation.x = -1.05;
    }
    if (actor.task.status === 'complete') {
      return;
    }
    if (actor.task.status === 'blocked') {
      actor.head.rotation.z = Math.sin(this.elapsed * 3.2) * 0.14;
      return;
    }
    if (actor.task.status === 'waiting') {
      actor.bodyRoot.position.y = Math.sin(this.elapsed * 1.8 + actor.task.id.length) * 0.0025;
      return;
    }

    if (actor.task.animationState === 'typing') {
      actor.leftArm.rotation.x = -1.18 + wave * 0.08;
      actor.rightArm.rotation.x = -1.18 - wave * 0.08;
    } else if (actor.task.animationState === 'checking') {
      actor.head.rotation.y = Math.sin(this.elapsed * 2.2) * 0.32;
      actor.rightArm.rotation.x = -0.68;
    } else {
      actor.leftArm.rotation.x = -0.75 + wave * 0.32;
      actor.rightArm.rotation.x = -0.68 - wave * 0.28;
      actor.bodyRoot.rotation.z = wave * 0.025;
    }
  }

  private refreshActorPresentation(): void {
    for (const actor of this.actors.values()) {
      const isHovered = actor.task.id === this.hoveredAgentId;
      const isHighlighted = actor.task.id === this.highlightedAgentId;
      const isSelected = actor.task.id === this.selectedAgentId;
      const isPersistent = actor.task.status === 'working' || actor.task.status === 'blocked';
      actor.labelParts.root.classList.toggle(
        'pv-workshop-agent-label--visible',
        isPersistent || isHovered || isHighlighted || isSelected,
      );
      actor.labelParts.root.classList.toggle('pv-workshop-agent-label--expanded', isHovered);
      actor.labelParts.root.classList.toggle('pv-workshop-agent-label--selected', isSelected);
      actor.labelParts.root.classList.toggle('pv-workshop-agent-label--highlighted', isHighlighted);

      const ringColor = isSelected
        ? SELECTED_YELLOW
        : actor.task.status === 'blocked'
          ? BLOCKED_ORANGE
          : actor.task.status === 'working' || actor.task.status === 'complete'
            ? WORKING_GREEN
            : WAITING_GREY;
      actor.ring.material.color.setHex(ringColor);
      actor.ring.material.opacity =
        isSelected || isHighlighted ? 0.9 : actor.task.status === 'waiting' ? 0.26 : 0.58;
      const ringScale = isSelected ? 1.35 : isHighlighted || isHovered ? 1.18 : 1;
      actor.ring.scale.setScalar(ringScale);
    }
  }

  private setHoveredAgent(agentId: string | null, notify: boolean): void {
    if (this.hoveredAgentId === agentId) {
      return;
    }
    this.hoveredAgentId = agentId;
    this.refreshActorPresentation();
    this.requestRender();
    if (notify) {
      this.options.onAgentHovered(agentId);
    }
  }

  private updateRaycast(event: PointerEvent): string | null {
    const bounds = this.renderer.domElement.getBoundingClientRect();
    if (bounds.width <= 0 || bounds.height <= 0) {
      return null;
    }
    this.pointer.set(
      ((event.clientX - bounds.left) / bounds.width) * 2 - 1,
      -((event.clientY - bounds.top) / bounds.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const intersection = this.raycaster.intersectObjects(this.hitMeshes, false)[0];
    return (intersection?.object.userData['agentId'] as string | null | undefined) ?? null;
  }

  private renderFrame = (time: number): void => {
    if (this.disposed || this.paused) {
      this.animationFrame = null;
      return;
    }
    if (
      this.renderProfile === 'software-adaptive' &&
      this.lastRenderCompletedAt !== 0 &&
      time - this.lastRenderCompletedAt < SOFTWARE_FRAME_INTERVAL_MS
    ) {
      this.animationFrame = window.requestAnimationFrame(this.renderFrame);
      return;
    }
    const delta =
      this.previousFrameTime === 0
        ? 0
        : Math.min(
            (time - this.previousFrameTime) / 1000,
            this.renderProfile === 'software-adaptive' ? 0.1 : 0.05,
          );
    this.previousFrameTime = time;
    this.elapsed += delta;

    const removedAgentIds: string[] = [];
    for (const actor of this.actors.values()) {
      if (this.animateActor(actor, delta)) {
        removedAgentIds.push(actor.task.id);
      }
    }
    removedAgentIds.forEach((agentId) => this.removeActor(agentId));
    for (const [actor, startedAt] of this.outgoingActors) {
      const progress = MathUtils.clamp((this.elapsed - startedAt) / 0.28, 0, 1);
      const opacity = 1 - smoothstep(progress);
      actor.root.scale.setScalar(Math.max(0.001, opacity));
      actor.labelParts.root.style.opacity = `${opacity}`;
      if (progress >= 1) {
        this.removeActorInstance(actor);
        this.outgoingActors.delete(actor);
      }
    }

    const cameraEase = this.reducedMotion ? 1 : Math.min(1, delta * 5.5);
    this.cameraTarget.lerp(this.cameraGoalTarget, cameraEase);
    this.camera.zoom = MathUtils.lerp(this.camera.zoom, this.cameraGoalZoom, cameraEase);
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(this.cameraTarget);

    if (this.options.mode === 'embedded') {
      this.parallaxX = MathUtils.lerp(this.parallaxX, this.parallaxGoalX, Math.min(1, delta * 4));
      this.parallaxY = MathUtils.lerp(this.parallaxY, this.parallaxGoalY, Math.min(1, delta * 4));
      this.camera.position.set(
        this.baseCameraPosition.x + this.parallaxX * 0.13,
        this.baseCameraPosition.y + this.parallaxY * 0.08,
        this.baseCameraPosition.z - this.parallaxX * 0.08,
      );
      this.camera.lookAt(this.cameraTarget);
    } else {
      this.controls.update(delta);
    }
    this.renderOnce();
    if (this.renderOnDemand) {
      this.animationFrame = null;
      return;
    }
    this.animationFrame = window.requestAnimationFrame(this.renderFrame);
  };

  private renderOnce(): void {
    if (!this.initialized || this.disposed) {
      return;
    }
    if (this.composer) {
      this.composer.render();
    } else {
      this.renderer.render(this.scene, this.camera);
    }
    this.labelRenderer.render(this.scene, this.camera);
    this.renderer.domElement.dataset['frameState'] = 'rendered';
    if (this.renderProfile === 'software-adaptive') {
      // Keep a real idle window after software rendering finishes. Measuring from frame start
      // would immediately saturate the main thread whenever a SwiftShader frame exceeds budget.
      this.lastRenderCompletedAt = performance.now();
    }
  }

  private start(): void {
    if (this.animationFrame !== null || this.paused || this.disposed) {
      return;
    }
    this.previousFrameTime = 0;
    this.lastRenderCompletedAt = 0;
    this.animationFrame = window.requestAnimationFrame(this.renderFrame);
  }

  private stop(): void {
    if (this.animationFrame !== null) {
      window.cancelAnimationFrame(this.animationFrame);
      this.animationFrame = null;
    }
  }

  private requestRender(): void {
    if (this.renderOnDemand && this.initialized) {
      this.renderer.domElement.dataset['frameState'] = 'pending';
      this.start();
    }
  }

  private removeActor(agentId: string): void {
    const actor = this.actors.get(agentId);
    if (!actor) {
      return;
    }
    this.actors.delete(agentId);
    this.removeActorInstance(actor);
  }

  private removeActorInstance(actor: AgentActor): void {
    actor.labelParts.root.remove();
    actor.root.removeFromParent();
    this.ownedMaterials.delete(actor.ring.material);
    actor.ring.material.dispose();
    for (const hitMesh of actor.hitMeshes) {
      const index = this.hitMeshes.indexOf(hitMesh);
      if (index >= 0) {
        this.hitMeshes.splice(index, 1);
      }
    }
  }

  private transitionActorsOut(): void {
    for (const actor of this.actors.values()) {
      actor.motion = null;
      actor.appearingAt = null;
      actor.labelParts.root.style.pointerEvents = 'none';
      this.outgoingActors.set(actor, this.elapsed);
    }
    this.actors.clear();
    this.hitMeshes.length = 0;
    this.chairs.forEach((chair) => chair.removeFromParent());
    this.chairs.clear();
    this.hoveredAgentId = null;
    this.highlightedAgentId = null;
    this.selectedAgentId = null;
  }

  private clearActors(): void {
    Array.from(this.actors.keys()).forEach((agentId) => this.removeActor(agentId));
    this.outgoingActors.forEach((_startedAt, actor) => this.removeActorInstance(actor));
    this.outgoingActors.clear();
    this.hitMeshes.length = 0;
    this.chairs.forEach((chair) => chair.removeFromParent());
    this.chairs.clear();
    this.hoveredAgentId = null;
    this.highlightedAgentId = null;
    this.selectedAgentId = null;
  }

  private material(
    color: number,
    roughness: number,
    metalness = 0,
    transparent = false,
  ): MeshStandardMaterial {
    const material = new MeshStandardMaterial({ color, roughness, metalness, transparent });
    this.ownedMaterials.add(material);
    return material;
  }

  private geometry<T extends BufferGeometry>(geometry: T): T {
    this.ownedGeometries.add(geometry);
    return geometry;
  }

  private handleControlStart = (): void => {
    this.cameraGoalTarget.copy(this.controls.target);
    this.cameraGoalZoom = this.camera.zoom;
  };

  private handleControlChange = (): void => {
    this.requestRender();
  };

  private handlePointerDown = (event: PointerEvent): void => {
    this.pointerDown = new Vector2(event.clientX, event.clientY);
  };

  private handlePointerMove = (event: PointerEvent): void => {
    const bounds = this.renderer.domElement.getBoundingClientRect();
    if (bounds.width > 0 && bounds.height > 0 && this.options.mode === 'embedded') {
      this.parallaxGoalX = ((event.clientX - bounds.left) / bounds.width - 0.5) * 2;
      this.parallaxGoalY = ((event.clientY - bounds.top) / bounds.height - 0.5) * 2;
      this.requestRender();
    }
    this.setHoveredAgent(this.updateRaycast(event), true);
  };

  private handlePointerUp = (event: PointerEvent): void => {
    const pointerDown = this.pointerDown;
    this.pointerDown = null;
    if (pointerDown && pointerDown.distanceTo(new Vector2(event.clientX, event.clientY)) > 6) {
      return;
    }
    const agentId = this.updateRaycast(event);
    if (agentId) {
      this.options.onAgentActivated(agentId);
    }
  };

  private handlePointerLeave = (): void => {
    this.parallaxGoalX = 0;
    this.parallaxGoalY = 0;
    this.requestRender();
    this.setHoveredAgent(null, true);
  };
}
