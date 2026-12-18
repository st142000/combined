"""Antigravity Skia & ModernGL Motion Graphics, Document, and UI Engine."""

from .constants import *
from .utils import Easing, jit_fast, is_numba_available
from .nodes import (
    Node,
    NodeGroup,
    Animation,
    ImageNode,
    SVGNode,
    CheckMarkNode,
    CrossMarkNode,
)
from .camera import (
    Camera2D,
    Camera3D,
    Quaternion,
    TabletopCamera,
    CameraDrift,
)
from .scene import (
    GameScene,
    render_scene,
    EndOfRender,
    RestartPreview,
    SceneTimeline,
    ActionTrack,
    KineticTypography,
    ParallelRenderManager,
    VideoProject,
    ContinuousStoryboardScene,
)
from .typesetting import (
    Formula,
    FormulaHighlight,
    TypstDocument,
    compile_typst,
    latex_to_typst,
    clear_svg_cache,
    build_skia_path,
    GLFormulaRenderer,
    get_shared_formula_renderer,
)

# ── Core Visual Buffers & Drawing Primitives ──────────────────────────────────
from .core import (
    Surface,
    Rect,
    ScreenPoint,
    compute_viewport_fit,
    SkiaFont,
    get_font,
    get_typeface,
    _parse_color,
)

# ── 3D Core & ModernGL Subsystem ──────────────────────────────────────────────
from .geometry.three_d import (
    Mesh3D,
    Wireframe,
    Axes3D,
    RotatingObject,
    Surface3D,
    Text3D,
    GL3DLight,
    GL3DCamera,
    GL3DMaterial,
    GL3DMesh,
    GL3DRenderer,
    get_shared_gl3d_renderer,
    GL3DScene,
    load_obj,
    load_stl,
    load_gltf,
    load_mesh,
    Group3D,
    Rotate3D,
    Orient3D,
    Move3D,
    Scale3D,
    OrbitCamera3D,
    FlyCamera3D,
    MaterialPulse3D,
)

# ── Geometry (2D & 3D Procedural Shapes) ───────────────────────────────────────
from .geometry import *

# ── Environment & Studio Backdrops ───────────────────────────────────────────
from .environment import (
    AnimatedBackground,
    ArchitecturalStudioBackdrop,
    LayeredAtmosphere,
    MathGridBackground,
    GradientBackground,
    NeuralNetworkBackground,
    PaperBackground,
    ParticleField,
    StarField,
    StudioRoomBackdrop,
)

# ── Unified Physics Simulation & Dynamics ────────────────────────────────────
from .physics import (
    RigidBody,
    Spring,
    Pendulum,
    SpringChain,
    ParticleSystem,
    Explosion,
    Trail,
    Ray,
    RayBundle,
    Lens,
    Mirror,
    OpticsScene,
    SineWave,
    WaveSuperposition,
    WavePacket,
    StandingWave,
)

# ── Character Rigging & Animation Engine ──────────────────────────────────────
from .characters import (
    PuppetCharacter,
    ManCharacter,
    WomanCharacter,
    CharacterPresets,
    CharacterConfig,
    Expression,
    FaceShape,
    BodyType,
    HairStyle,
    ShirtStyle,
)

# ── Procedural Assets Engine ──────────────────────────────────────────────────
from .assets import (
    AssetRenderer,
    Rocket,
    Car,
    Blackboard,
    Monitor,
    PerspectiveStage,
    AssetBase,
    AssetBounds,
)

# ── Mathematical Graphs & Visualization ─────────────────────────────────────────
from .graphs import *

# ── High-Fidelity Google Skia UI Engine ────────────────────────────────────────
from .ui import *

# ── Presentation Engine (PowerPoint .pptx & 16:9 PDF Slides) ─────────────────
from .presentation import (
    SlideDeck,
    SLIDE_THEMES,
)

# ── Technical & Business Document Engine (Typst A4/Letter PDF & Carousels) ────
from .documents import (
    PDFDocument,
    PDFCarousel,
    DOC_THEMES,
    CAROUSEL_PRESETS,
    CAROUSEL_THEMES,
    compile_pdf,
    create_whitepaper,
    create_carousel,
)

# ── Marketing Graphics & Visual Asset Studio (Thumbnails & Social) ───────────
from .graphics import (
    GraphicCanvas,
    GRAPHIC_PRESETS,
)

# ── Shaders & ModernGL Post-Processing ────────────────────────────────────────
from . import shaders
from .shaders import (
    PostProcessingConfig,
    CinematicPostProcessor,
    GL2DRenderer,
    get_shared_gl2d_renderer,
    is_moderngl_available,
    get_shared_moderngl_context,
    make_shared_context_current,
)

# ── Visual Director & Layout ──────────────────────────────────────────────────
from .editor import SceneLayout, run_director

# ── Media & Vector Export Engine (Video I/O, Animated SVG, GIF & Web Player) ──
from .media import (
    VideoReader,
    MediaTools,
    AnimatedSVG,
    GIFExporter,
    create_gif_from_images,
    export_scene_to_gif,
    WebPlayerExporter,
    export_scene_to_web_bundle,
)

# ── Standalone Vector Lottie & dotLottie Engine ────────────────────────────────
from .lottie import (
    LottieProject,
    LottieShapeLayer,
    LottieTrimPath,
    LottieRepeater,
    LottieRoundedCorners,
    svg_path_to_lottie_paths,
    parse_svg_file,
    open_lottie_preview,
    generate_preview_html,
    create_success_checkmark,
    create_loading_spinner,
    create_pulse_ring_badge,
    create_warning_attention,
)

# ── Unified Scene Export Pipeline (Registry & Strategies) ──────────────────────
from .export import (
    ExportRegistry,
    ExportResult,
    BaseSceneExporter,
    export_scene,
)

# ── Audio & Acoustic Analysis Subsystem ───────────────────────────────────────
from . import audio

# ── Biology, Clinical Human Anatomy & Hospital Diagnostic Tools ──────────────
from . import biology

__all__ = [name for name in globals() if not name.startswith("_")]

