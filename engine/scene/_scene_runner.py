"""CLI argument parsing, resolution preset resolution, and render dispatch for GameScene."""

import argparse
import os
import re
import shutil
import sys
from typing import Any, Dict, List, Optional

from engine.constants import LOGICAL_H, LOGICAL_W
from engine.scene.parallel import ParallelRenderManager, detect_optimal_workers, detect_total_frames
from engine.shaders import get_hardware_render_info
from engine.typesetting import clear_svg_cache

__all__ = ["render_scene"]

_ACTION_FLAGS = (
    "--edit", "--preview", "--render", "-r", "--sd", "--480p", "--dev",
    "--hd", "--720p", "--fhd", "--1080p", "--final", "--2k", "--1440p", "--qhd",
    "--4k", "--2160p", "--uhd", "--still", "--photo", "--gif", "--web",
    "--html", "--wasm", "--blur", "--motion-blur",
    "--draft", "--proxy", "--master", "--profile-sample", "--preflight",
)


def _build_cli_parser() -> argparse.ArgumentParser:
    """Builds the non-exiting GameScene CLI flag parser."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--edit", "-e", action="store_true", help="Launch interactive Visual Director")
    parser.add_argument("--preview", "-p", action="store_true", help="Interactive real-time preview player")
    parser.add_argument("--render", "-r", action="store_true", help="Render production video")
    parser.add_argument("--test", "-t", action="store_true", help="Run automated test suite")
    parser.add_argument("-o", "--output", type=str, default=None, help="Output video file path")
    parser.add_argument("--sd", "--480p", "--dev", action="store_true", dest="is_sd")
    parser.add_argument("--hd", "--720p", action="store_true", dest="is_hd")
    parser.add_argument("--fhd", "--1080p", "--final", action="store_true", dest="is_fhd")
    parser.add_argument("--2k", "--1440p", "--qhd", action="store_true", dest="is_2k")
    parser.add_argument("--4k", "--2160p", "--uhd", action="store_true", dest="is_4k")
    parser.add_argument("--draft", "--proxy", action="store_true", dest="draft")
    parser.add_argument("--master", action="store_true", dest="master")
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--profile-sample", "--preflight", type=int, nargs="?", const=24, default=None, dest="profile_sample")
    parser.add_argument("--still", "--photo", type=int, nargs="?", const=-1, default=None)
    parser.add_argument("--gif", type=str, nargs="?", const="default", default=None)
    parser.add_argument("--web", "--html", "--wasm", type=str, nargs="?", const="default", default=None)
    parser.add_argument("--start", type=float, default=None)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument("--post", "--bloom", "--cinematic", action="store_true", dest="post")
    parser.add_argument("--no-post", action="store_true", dest="no_post")
    parser.add_argument("--blur", "--motion-blur", action="store_true", dest="motion_blur")
    parser.add_argument("--samples", "--blur-samples", type=int, default=None)
    parser.add_argument("--shutter", "--shutter-angle", type=float, default=None)
    parser.add_argument("--shutter-curve", "--blur-curve", type=str, default=None, choices=["gaussian", "box", "triangle"])
    parser.add_argument("--workers", "-w", type=str, default=None)
    parser.add_argument("--watch", "-W", action="store_true", dest="watch")
    parser.add_argument("--no-mp", "--no-multiprocessing", action="store_true", dest="no_mp")
    parser.add_argument("--clean-cache", "--flush-cache", action="store_true", dest="clean_cache")
    parser.add_argument("--preset", type=str, default=None, choices=["ultrafast", "veryfast", "faster", "fast", "medium", "slow"])
    parser.add_argument("--supersample", "--ssaa", type=float, default=None)
    parser.add_argument("--alpha", "--transparent", action="store_true", dest="alpha")
    parser.add_argument("--benchmark", "--bench", "--profile", action="store_true", dest="benchmark")
    parser.add_argument("--worker-chunk", nargs=4, default=None, help=argparse.SUPPRESS)
    return parser


def _resolve_output_filename(scene_class, args: argparse.Namespace, output_file: Optional[str], kwargs: Dict[str, Any]) -> str:
    """Derives target output filename and updates alpha/preset/benchmark kwargs."""
    cli_out = getattr(args, "output", None)
    if cli_out:
        out = cli_out
    elif not output_file or output_file == "output.mp4":
        script = sys.argv[0] if sys.argv and sys.argv[0] else ""
        stem = os.path.splitext(os.path.basename(script))[0]
        if stem and stem not in ("-c", "", "python", "pytest"):
            out = f"{stem}.mp4"
        else:
            cname = scene_class.__name__
            if cname.endswith("Scene") and len(cname) > 5:
                cname = cname[:-5]
            s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", cname)
            snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()
            out = f"{snake}.mp4"
    else:
        out = output_file

    if getattr(args, "alpha", False) or any(f in sys.argv for f in ("--alpha", "--transparent")):
        if "--webm" in sys.argv or out.lower().endswith(".webm"):
            out = out if out.lower().endswith(".webm") else out.rsplit(".", 1)[0] + ".webm"
        elif out.endswith(".mp4"):
            out = out[:-4] + ".mov"
        kwargs["export_alpha"] = True
    elif "--webm" in sys.argv and not out.lower().endswith(".webm"):
        out = out.rsplit(".", 1)[0] + ".webm"

    is_draft = bool(getattr(args, "draft", False) or any(f in sys.argv for f in ("--draft", "--proxy")))
    is_master = bool(getattr(args, "master", False) or "--master" in sys.argv) and not is_draft
    if is_draft:
        kwargs["draft_mode"] = True
        kwargs.setdefault("quality", "medium")
        kwargs["preset"] = getattr(args, "preset", None) or "ultrafast"
    elif is_master:
        kwargs.setdefault("quality", "best")
        if getattr(args, "preset", None):
            kwargs["preset"] = args.preset
        else:
            kwargs.setdefault("preset", "medium")
    elif getattr(args, "preset", None):
        kwargs["preset"] = args.preset

    if getattr(args, "no_post", False) or "--no-post" in sys.argv:
        kwargs["force_no_post"] = True
    if getattr(args, "benchmark", False) or any(f in sys.argv for f in ("--benchmark", "--bench", "--profile")):
        kwargs["benchmark"] = True
    return out


def _detect_modes(args: argparse.Namespace) -> Dict[str, bool]:
    """Extracts mutually non-exclusive CLI execution mode booleans."""
    return {
        "test": getattr(args, "test", False) or any(f in sys.argv for f in ("--test", "-t")),
        "preview": getattr(args, "preview", False) or any(f in sys.argv for f in ("--preview", "-p")),
        "watch": getattr(args, "watch", False) or any(f in sys.argv for f in ("--watch", "-W")),
        "edit": getattr(args, "edit", False) or any(f in sys.argv for f in ("--edit", "-e")),
        "render": getattr(args, "render", False) or any(f in sys.argv for f in ("--render", "-r")),
        "draft": getattr(args, "draft", False) or any(f in sys.argv for f in ("--draft", "--proxy")),
        "master": getattr(args, "master", False) or "--master" in sys.argv,
        "profile_sample": getattr(args, "profile_sample", None) is not None or any(f in sys.argv for f in ("--profile-sample", "--preflight")),
        "still": getattr(args, "still", None) is not None or any(f in sys.argv for f in ("--still", "--photo")),
        "gif": getattr(args, "gif", None) is not None or any(f.startswith("--gif") for f in sys.argv),
        "web": getattr(args, "web", None) is not None or any(f.startswith(("--web", "--html", "--wasm")) for f in sys.argv),
        "worker": getattr(args, "worker_chunk", None) is not None or "--worker-chunk" in sys.argv,
    }


def _maybe_run_test_suite(scene_class, mod: Any, modes: Dict[str, bool], kwargs: Dict[str, Any]) -> None:
    """Runs automated test suite and exits if test mode is requested or defaulted."""
    test_suite = kwargs.pop("test_suite", None) or getattr(scene_class, "test_suite", None)
    if test_suite is None and mod:
        for cand in ("run_all_physics_test_suite", "run_test_suite", "run_tests", "test_suite", "test"):
            fn = getattr(mod, cand, None)
            if callable(fn):
                test_suite = fn
                break

    has_action = any(modes[k] for k in ("preview", "edit", "render", "profile_sample", "still", "gif", "web", "worker"))
    if not (modes["test"] or (test_suite and not has_action)):
        return
    if test_suite:
        res = test_suite()
        script_path = os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else "scene.py"
        print(f"Tip: Run 'python {script_path} --preview' to launch the interactive real-time visual showcase.\n")
        sys.exit(0 if (not isinstance(res, bool) or res) else 1)
    print(f"[!] No automated test suite found for {scene_class.__name__}.")
    sys.exit(1)


def _apply_resolution_presets(
    scene_class, mod: Any, args: argparse.Namespace, modes: Dict[str, bool], kwargs: Dict[str, Any]
) -> None:
    """Resolves vertical/landscape orientation and populates width/height/supersample."""
    script_name = (sys.argv[0] or "").lower().replace("\\", "/")
    is_vertical = (
        kwargs.get("height", 0) > kwargs.get("width", 0)
        or getattr(scene_class, "LOGICAL_H", 0) > getattr(scene_class, "LOGICAL_W", 0)
        or (mod is not None and ((getattr(mod, "LOGICAL_H", 0) > getattr(mod, "LOGICAL_W", 0)) or (getattr(mod, "LH", 0) > getattr(mod, "LW", 0))))
        or any(k in script_name for k in ("/shorts/", "/short/"))
    )

    res_flags = [
        ("4K", getattr(args, "is_4k", False) or any(f in sys.argv for f in ("--4k", "--2160p", "--uhd"))),
        ("2K", getattr(args, "is_2k", False) or any(f in sys.argv for f in ("--2k", "--1440p", "--qhd"))),
        ("FHD", getattr(args, "is_fhd", False) or any(f in sys.argv for f in ("--fhd", "--1080p", "--final"))),
        ("HD", getattr(args, "is_hd", False) or any(f in sys.argv for f in ("--hd", "--720p"))),
        ("SD", getattr(args, "is_sd", False) or any(f in sys.argv for f in ("--sd", "--480p", "--dev"))),
    ]
    res_mode = next((name for name, active in res_flags if active), None)
    is_interactive = modes["preview"] or modes["edit"]
    if res_mode is None:
        if modes.get("draft"):
            res_mode = "HD"
        elif modes.get("master"):
            res_mode = "4K"
        elif not (kwargs.get("width") and kwargs.get("height")):
            res_mode = "HD" if (is_interactive or modes["web"]) else "FHD"

    fps_arg = getattr(args, "fps", None)
    if fps_arg is not None:
        kwargs["fps"] = max(1, int(fps_arg))
    elif modes.get("draft"):
        kwargs["fps"] = 30
    elif modes.get("master"):
        kwargs["fps"] = 60
    else:
        kwargs.setdefault("fps", getattr(mod, "FPS", 30) if mod else 30)

    if not res_mode:
        return

    dims = {
        "SD": (540, 960) if is_vertical else (854, 480),
        "HD": (720, 1280) if is_vertical else (1280, 720),
        "FHD": (1080, 1920) if is_vertical else (1920, 1080),
        "2K": (1440, 2560) if is_vertical else (2560, 1440),
        "4K": (2160, 3840) if is_vertical else (3840, 2160),
    }[res_mode]
    kwargs["width"], kwargs["height"] = dims
    ss_arg = getattr(args, "supersample", None)
    kwargs["supersample"] = max(1.0, float(ss_arg)) if ss_arg is not None else 1.0
    if not getattr(args, "worker_chunk", None):
        hw_info = get_hardware_render_info()
        orient = " Vertical" if is_vertical else " Landscape"
        tag = "Draft Proxy" if modes.get("draft") else ("Master 4K" if modes.get("master") else "Resolution preset")
        if is_interactive:
            print(f"[*] Preview Resolution: {res_mode} ({dims[0]}x{dims[1]}{orient}) [Use --fhd for 1080p, --sd for 480p]")
        else:
            print(f"[*] {tag:<18}: {res_mode} ({dims[0]}x{dims[1]}{orient}) @ {kwargs['fps']}fps")
        print(f"[*] Hardware / GPU    : {hw_info['summary']}\n")


def _apply_cli_scene_modifiers(scene_obj: Any, args: argparse.Namespace) -> None:
    """Applies global CLI flags (draft/master overrides, post-processing, temporal motion blur)."""
    is_draft = bool(getattr(args, "draft", False) or any(f in sys.argv for f in ("--draft", "--proxy")))
    is_master = bool(getattr(args, "master", False) or "--master" in sys.argv) and not is_draft
    no_post = bool(getattr(args, "no_post", False) or "--no-post" in sys.argv)

    if is_draft:
        scene_obj._draft_mode = True
        scene_obj._force_no_post = True
        scene_obj._force_no_dof = True
        scene_obj._force_no_blur = True
        scene_obj.set_post_processing(False)
        scene_obj.enable_depth_of_field(False)
        scene_obj.disable_motion_blur()
        return

    if no_post:
        scene_obj._force_no_post = True
        scene_obj.set_post_processing(False)
    elif getattr(args, "post", False) or is_master or any(f in sys.argv for f in ("--post", "--bloom", "--cinematic")):
        scene_obj.set_post_processing(True)

    if getattr(args, "motion_blur", False) or any(f in sys.argv for f in ("--blur", "--motion-blur")):
        scene_obj.enable_motion_blur(
            samples=getattr(args, "samples", None) or 8,
            shutter_angle=getattr(args, "shutter", None) or 180.0,
            curve=getattr(args, "shutter_curve", None) or "gaussian",
        )


def _dispatch_export_modes(
    scene_class, args: argparse.Namespace, modes: Dict[str, bool], output_file: str, kwargs: Dict[str, Any]
) -> bool:
    """Handles --still, --gif, and --web export flags; returns True if handled."""
    dispatches = [
        ("still", modes["still"], ".png", getattr(args, "still", None), {"frame_idx": getattr(args, "still", 0) if getattr(args, "still", -1) not in (None, -1) else 0}),
        ("gif", modes["gif"], ".gif", getattr(args, "gif", "default"), {}),
        ("web", modes["web"], ".html", getattr(args, "web", getattr(args, "html", getattr(args, "wasm", "default"))), {}),
    ]
    for fmt, is_active, def_ext, cli_val, extra_kwargs in dispatches:
        if not is_active:
            continue
        base_out = os.path.splitext(output_file)[0]
        if fmt == "still":
            out_path = f"{base_out}_frame_{extra_kwargs['frame_idx']}{def_ext}"
        else:
            out_path = f"{base_out}{def_ext}" if (not cli_val or cli_val == "default") else cli_val
        scene = scene_class(**kwargs)
        _apply_cli_scene_modifiers(scene, args)
        scene.export(out_path, format=fmt, **extra_kwargs)
        return True
    return False


def _forwarded_worker_flags() -> List[str]:
    """Filters master-only CLI flags before spawning chunk worker processes."""
    forwarded: List[str] = []
    skip_next = False
    for arg in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if arg in ("--workers", "-w"):
            skip_next = True
            continue
        if arg.startswith("--workers=") or arg in ("--no-mp", "--no-multiprocessing", "--clean-cache", "--flush-cache"):
            continue
        forwarded.append(arg)
    return forwarded


def _try_multiprocess_render(
    scene_class, args: argparse.Namespace, output_file: str, kwargs: Dict[str, Any]
) -> bool:
    """Coordinates parallel multi-worker rendering when eligible; returns True on completion."""
    disable_mp = (
        getattr(args, "no_mp", False) or "--no-mp" in sys.argv or "--no-multiprocessing" in sys.argv
        or getattr(args, "alpha", False) or "--alpha" in sys.argv or "--transparent" in sys.argv
    )
    workers_arg = kwargs.pop("workers", None) or args.workers
    if disable_mp or workers_arg in ("1", 1) or shutil.which("ffmpeg") is None:
        return False

    tot_frames = detect_total_frames(scene_class, scene_kwargs=kwargs, cli_args=args)
    global_start = int(args.start * kwargs.get("fps", 30)) if args.start is not None else 0
    if args.start is not None and getattr(args, "end", None) is None and tot_frames is not None:
        if global_start >= tot_frames:
            print(f"[!] --start ({args.start}s, frame {global_start}) >= total frames ({tot_frames}); skipping multiprocess render.")
            return False
        tot_frames = max(1, tot_frames - global_start)
    pp_active = bool(getattr(args, "post", False) or getattr(args, "master", False) or any(f in sys.argv for f in ("--post", "--bloom", "--cinematic", "--master"))) and not (
        getattr(args, "no_post", False) or "--no-post" in sys.argv
    )
    mb_active = bool(
        getattr(args, "motion_blur", False) or any(f in sys.argv for f in ("--blur", "--motion-blur")) or kwargs.get("motion_blur", False)
    )
    num_workers = detect_optimal_workers(
        workers_arg, total_frames=tot_frames,
        width=int(kwargs.get("width", LOGICAL_W)), height=int(kwargs.get("height", LOGICAL_H)),
        supersample=float(kwargs.get("supersample", 1.0) or 1.0),
        post_processing=pp_active, motion_blur=mb_active,
    )
    has_explicit_workers = workers_arg is not None and str(workers_arg).lower() not in ("auto", "none", "0")
    if not (num_workers > 1 and tot_frames and (tot_frames >= 90 or has_explicit_workers)):
        return False

    manager = ParallelRenderManager(
        scene_class=scene_class, output_file=output_file,
        num_workers=num_workers, total_frames=tot_frames, scene_kwargs=kwargs,
        global_start_frame=global_start, forwarded_cli_args=_forwarded_worker_flags(),
    )
    if manager.run():
        return True
    print("[!] Multiprocess render failed or was cancelled. Falling back to single-process render...")
    return False


def render_scene(scene_class, output_file: Optional[str] = None, **kwargs):
    """Universal CLI/programmatic dispatcher for test, export, preview, edit, and MP4 render modes."""
    assert "pygame" not in sys.modules, "FATAL: Foreign engine detected in runtime!"
    args, _ = _build_cli_parser().parse_known_args()
    out_file = _resolve_output_filename(scene_class, args, output_file, kwargs)
    modes = _detect_modes(args)
    mod = sys.modules.get(scene_class.__module__) if hasattr(scene_class, "__module__") else None
    _maybe_run_test_suite(scene_class, mod, modes, kwargs)

    if kwargs.pop("default_action", None) == "preview" and not modes["render"] and not modes["still"] and not modes["worker"]:
        modes["preview"] = True
    _apply_resolution_presets(scene_class, mod, args, modes, kwargs)

    if getattr(args, "clean_cache", False) or any(f in sys.argv for f in ("--clean-cache", "--flush-cache")):
        clear_svg_cache()
        if not any(f in sys.argv for f in _ACTION_FLAGS):
            return

    if modes.get("profile_sample"):
        scene = scene_class(**kwargs)
        _apply_cli_scene_modifiers(scene, args)
        start_f = int(args.start * scene.fps) if args.start is not None else scene.start_frame
        end_f = int(args.end * scene.fps) if args.end is not None else scene.end_frame
        n_samples = int(getattr(args, "profile_sample", 24) or 24)
        scene.profile_sample_frames(max_samples=n_samples, start_frame=start_f, end_frame=end_f)
        return

    if _dispatch_export_modes(scene_class, args, modes, out_file, kwargs):
        return

    if args.worker_chunk is not None:
        _, start_f, end_f, chunk_out = args.worker_chunk
        scene = scene_class(**kwargs)
        scene.start_frame, scene.end_frame = int(start_f), int(end_f)
        total_workers = kwargs.get("total_workers")
        if total_workers is None:
            try:
                total_workers = max(1, int(args.workers)) if args.workers is not None else 4
            except (TypeError, ValueError):
                total_workers = 4
        scene._is_worker_chunk, scene._total_workers = True, int(total_workers)
        _apply_cli_scene_modifiers(scene, args)
        scene.render(chunk_out)
        return

    if modes["edit"] or modes["preview"]:
        scene = scene_class(**kwargs)
        _apply_cli_scene_modifiers(scene, args)
        start_f = int(args.start * scene.fps) if args.start is not None else (scene.start_frame or 0)
        if modes["edit"]:
            scene.edit(start_frame=start_f)
        else:
            scene.preview(start_frame=start_f, watch=modes["watch"], scene_class=scene_class, scene_kwargs=kwargs)
        return

    if _try_multiprocess_render(scene_class, args, out_file, kwargs):
        return

    scene = scene_class(**kwargs)
    _apply_cli_scene_modifiers(scene, args)
    if args.start is not None:
        scene.start_frame = int(args.start * scene.fps)
    if args.end is not None:
        scene.end_frame = int(args.end * scene.fps)
    scene.render(out_file)
