"""Theme tokens, parameter type predicates, labels, categories, and bounds for inspector widgets."""

from typing import Any, Dict, Tuple

__all__ = [
    "PANEL_BG",
    "PANEL_BORDER",
    "ACCENT_CYAN",
    "ACCENT_TEAL",
    "ACCENT_PINK",
    "ACCENT_YELLOW",
    "SLIDER_BG",
    "SLIDER_FG",
    "THUMB_COL",
    "THUMB_BORDER",
    "TEXT_WHITE",
    "TEXT_DIM",
    "TEXT_MUTED",
    "CAT_HEADER_BG",
    "SCROLLBAR_BG",
    "SCROLLBAR_FG",
    "EXCLUDED_PARAMS",
    "CHARACTER_ENUM_MAPS",
    "is_color_param",
    "is_bool_param",
    "is_numeric_param",
    "format_label",
    "get_category_for_param",
    "get_numeric_bounds",
]

PANEL_BG = (14, 18, 28, 248)
PANEL_BORDER = (38, 50, 72)
ACCENT_CYAN = (0, 229, 255)
ACCENT_TEAL = (0, 240, 180)
ACCENT_PINK = (255, 64, 129)
ACCENT_YELLOW = (255, 215, 60)
SLIDER_BG = (28, 36, 52)
SLIDER_FG = (0, 210, 240)
THUMB_COL = (255, 255, 255)
THUMB_BORDER = (0, 180, 216)
TEXT_WHITE = (235, 242, 252)
TEXT_DIM = (130, 148, 175)
TEXT_MUTED = (85, 100, 125)
CAT_HEADER_BG = (20, 26, 40)
SCROLLBAR_BG = (24, 30, 44)
SCROLLBAR_FG = (60, 78, 108)

EXCLUDED_PARAMS = {
    "self", "cls", "x", "y", "surface", "camera", "frame", "rect", "args", "kwargs",
    "center_x", "center_y", "formula_obj", "start_frame", "anchor_a", "anchor_b",
    "pivot", "pos", "bounds", "nodes", "waves", "surfaces", "elements", "rays",
    "particles", "trail", "canvas", "screen", "label_font", "font", "optics_scene",
    "background", "bg_grid", "video_writer", "body_w", "body_h",
}

_COLOR_KEYS = {
    "color", "fill_color", "stroke_color", "edge_color", "vert_color", "border_color",
    "background_stroke_color", "origin_dot_color", "floor_color", "back_wall_color",
    "side_wall_color", "front_drop_color", "result_color", "bob_color", "bob2_color",
    "focal_color", "trail_color", "color_compressed", "color_stretched",
    "backing_color", "envelope_color",
}

_BOOL_KEYS = {
    "fill", "glow", "smooth", "equal_aspect", "dash_stroke", "clockwise", "origin_dot",
    "sharp_corners", "shading", "backface_cull", "wireframe", "show_sheen", "show_border",
    "show_pulse", "glasses", "hat", "bowtie", "tie", "direction_back", "drop_shadow",
    "gaze_tracking", "idle_breathing", "show_eyeline", "fade", "color_spread",
}

_CUSTOM_LABELS: Dict[str, str] = {
    "stiffness": "Spring Stiffness (k)", "k": "Spring Stiffness (k)",
    "rest_length": "Spring Rest Length (L₀)", "coils": "Coil Cycles",
    "coil_width": "Coil Amplitude", "damping": "Damping Coefficient (c)",
    "c": "Damping Coefficient (c)", "mass": "Body Mass (m)",
    "mass1": "Bob 1 Mass (m₁)", "mass2": "Bob 2 Mass (m₂)",
    "arm_length": "Rod 1 Length (L₁)", "arm2_length": "Rod 2 Length (L₂)",
    "L1": "Rod 1 Length (L₁)", "L2": "Rod 2 Length (L₂)",
    "angle": "Angle (θ)", "angle2": "Angle 2 (θ₂)",
    "angle_vel": "Angular Velocity (ω)", "angle2_vel": "Angular Velocity 2 (ω₂)",
    "bob_radius": "Mass Bob Radius", "bob2_radius": "Bob 2 Radius",
    "gravity": "Gravitational Pull", "vx": "Velocity X (vx)", "vy": "Velocity Y (vy)",
    "restitution": "Restitution (bounciness)", "trail_len": "Motion Trail Length",
    "n_masses": "Chain Masses Count", "end_len": "Entry/Exit Segment Length",
    "show_force": "Show Force Magnitude", "show_trail": "Show Motion Trail",
    "focal_length": "Focal Length (f)", "thickness": "Lens Center Thickness",
    "n2": "Refractive Index (n₂)", "n_rays": "Number of Laser Rays",
    "spacing": "Ray Beam Spacing", "max_length": "Max Beam Length",
    "divergence": "Beam Divergence Angle", "max_bounces": "Max Optical Reflections",
    "show_focal": "Show Focal Markers & Axis", "fade": "Ray Beam Fading",
    "amplitude": "Wave Amplitude (A)", "wavelength": "Wavelength (λ)",
    "speed": "Propagation Speed (v)", "sigma": "Packet Width (σ)",
    "phase": "Wave Phase Offset (φ)", "show_envelope": "Show Wave Envelope",
    "show_components": "Show Component Waves", "ghost_alpha": "Ghost Component Opacity",
    "fill": "Fill Area Under Wave", "fill_alpha": "Wave Fill Opacity",
    "resolution": "Wave Sample Resolution", "count": "Particle Burst Count",
    "emit_rate": "Particle Emit Rate", "result_color": "Resultant Wave Color",
    "bob_color": "Bob Mass Color", "bob2_color": "Bob 2 Mass Color",
    "focal_color": "Focal Marker Color", "trail_color": "Motion Trail Color",
    "color_compressed": "Compressed Coil Color", "color_stretched": "Stretched Coil Color",
    "backing_color": "Mirror Backing Color", "envelope_color": "Envelope Line Color",
    "w": "Width", "h": "Height", "c_monitor": "Casing Color",
    "c_screen": "Screen Face Color", "bg_color": "Background Color",
    "border_color": "Border Glow Color", "border_width": "Border Width",
    "frame_color": "Frame Wood Color", "board_color": "Chalkboard Face Color",
    "tray_top_color": "Chalk Tray Top", "tray_bottom_color": "Chalk Tray Bottom",
    "body_color": "Chassis Body Color", "fin_color": "Fins & Cone Color",
    "window_color": "Glass Window Color", "border_radius": "Corner Radius",
    "pad_bottom": "Bottom Chin Pad", "tray_h": "Chalk Tray Height",
    "dot_radius": "Center Dot Radius", "pulse_size": "Radar Pulse Size",
    "pulse_speed": "Radar Pulse Speed", "pulse_thickness": "Radar Pulse Width",
    "show_pulse": "Show Radar Pulse", "inner_ratio": "Inner Star Ratio",
    "fov": "Perspective FOV", "show_flame": "Supersonic Flame",
    "axis_color": "Axes Line Color", "axis_thickness": "Axis Line Width",
    "axis_width": "Axis Line Width", "axis_extend": "Axis Extend Length",
    "arrow_size": "Arrowhead Size", "show_arrows": "Show Axis Arrows",
    "show_x_axis": "Show X-Axis Line", "show_y_axis": "Show Y-Axis Line",
    "tick_size": "Tick Mark Length", "tick_length": "Tick Mark Length",
    "tick_minor_length": "Minor Tick Length", "tick_thickness": "Tick Line Width",
    "tick_width": "Tick Line Width", "tick_color": "Tick & Label Color",
    "tick_font_size": "Tick Label Font Size", "tick_label_offset": "Tick Label Offset",
    "show_ticks": "Show Tick Marks", "show_tick_labels": "Show Tick Numeric Labels",
    "origin_dot": "Show Origin Dot", "origin_dot_radius": "Origin Dot Radius",
    "origin_dot_color": "Origin Dot Color", "grid_color": "Grid Lines Color",
    "grid_alpha": "Grid Line Opacity", "grid_thickness": "Grid Line Width",
    "show_grid": "Show Coordinate Grid", "curve_color": "Curve Stroke Color",
    "curve_thickness": "Curve Line Width", "line_width": "Curve Stroke Width",
    "stroke_width": "Stroke Line Width", "stroke_color": "Stroke Color",
    "stroke_opacity": "Stroke Opacity", "fill_color": "Fill Face Color",
    "fill_opacity": "Fill Opacity", "background_stroke_color": "Glow Outline Color",
    "background_stroke_width": "Glow Outline Width",
    "background_stroke_opacity": "Glow Outline Opacity",
    "dash_stroke": "Dashed Line Stroke", "dash_length": "Dash Mark Length",
    "dash_gap": "Dash Gap Length", "sheen_factor": "Specular Sheen",
    "sheen_height": "Sheen Highlight Height", "sheen_alpha": "Sheen Opacity",
    "show_sheen": "Show Specular Sheen", "show_border": "Show Border Glow",
    "glow_color": "Curve Glow Color", "glow_alpha": "Curve Glow Opacity",
    "glow_thickness": "Curve Glow Width", "show_curve": "Show Plotted Curve",
    "x_scale": "X-Axis Grid Scale", "y_scale": "Y-Axis Grid Scale",
    "x_min": "X Domain Min (x_min)", "x_max": "X Domain Max (x_max)",
    "y_min": "Y Range Min (y_min)", "y_max": "Y Range Max (y_max)",
    "z_min": "Z Min Range", "z_max": "Z Max Range",
    "x_step": "X Tick Interval (x_step)", "y_step": "Y Tick Interval (y_step)",
    "z_step": "Z Tick Interval (z_step)", "rotation_speed": "Rotation Speed",
    "edge_color": "3D Edge Wireframe", "face_alpha": "3D Face Opacity",
    "edge_alpha": "3D Edge Opacity", "show_faces": "Show 3D Faces",
    "show_edges": "Show 3D Edges", "show_verts": "Show 3D Vertices",
    "vert_radius": "3D Vertex Dot Radius", "vert_color": "3D Vertex Color",
    "stage_y_offset": "Stage Vertical Offset", "depth_y": "Perspective Depth Y",
    "top_w": "Stage Back Width", "bot_w": "Stage Front Width",
    "bottom_pad": "Stage Bottom Chin", "floor_color": "Stage Floor Color",
    "back_wall_color": "Stage Back Wall Color", "scale_factor": "Character Scale Factor",
    "arm_l_angle": "Left Shoulder Angle", "arm_r_angle": "Right Shoulder Angle",
    "elbow_l_angle": "Left Elbow Angle", "elbow_r_angle": "Right Elbow Angle",
    "leg_l_angle": "Left Hip Angle", "leg_r_angle": "Right Hip Angle",
    "knee_l_angle": "Left Knee Angle", "knee_r_angle": "Right Knee Angle",
    "head_angle": "Head Tilt Angle", "expression_idx": "Facial Expression (0-5)",
    "preset_idx": "Character Preset (0-12)", "hair_style_idx": "Hairstyle Preset (0-9)",
    "face_shape_idx": "Face Shape (0-4)", "body_type_idx": "Body Type (0-4)",
    "shirt_style_idx": "Shirt Style (0-4)", "glasses_style_idx": "Glasses Style (0-3)",
    "glasses_scale": "Glasses Frame Scale", "glasses_width_scale": "Glasses Frame Width",
    "glasses_height_scale": "Glasses Frame Height", "glasses_color": "Glasses Frame Color",
    "hat_style_idx": "Hat Style (0-2)", "hat_color": "Hat Color",
    "bowtie_color": "Bowtie Color", "tie": "Accessory: Necktie",
    "tie_style_idx": "Tie Style", "tie_color": "Necktie Color",
    "arm_thickness": "Arm Thickness Factor", "direction_back": "Turn Back to Camera",
    "glasses": "Accessory: Glasses", "hat": "Accessory: Hat", "bowtie": "Accessory: Bowtie",
    "shirt_color": "Shirt Color", "pants_color": "Pants Color",
    "shoes_color": "Shoes Color", "skin_color": "Custom Skin Tone",
    "hair_color_rgb": "Custom Hair Color", "gaze_tracking": "Auto Gaze Tracking",
    "gaze_x": "Manual Gaze Offset X", "gaze_y": "Manual Gaze Offset Y",
    "show_eyeline": "Show Gaze Eyeline Vector", "idle_breathing": "Idle Breathing Animation",
    "idle_speed": "Breathing Speed Factor", "mouth_y_offset": "Mouth Vertical Offset",
    "height_factor": "Body Height Factor", "width_factor": "Body Width Factor",
    "limb_thickness": "Limb Thickness Factor", "eye_size": "Eyeball Size Factor",
    "pupil_size": "Pupil Radius Factor", "eye_spacing": "Eye Spacing Factor",
    "brow_spacing": "Eyebrow Spacing Factor", "brow_y_offset": "Eyebrow Height Offset",
    "face_width": "Face Width Factor", "face_height": "Face Height Factor",
    "jaw_width": "Jaw Width Factor", "chin_length": "Chin Length Factor",
    "cheek_fullness": "Cheek Fullness Factor", "forehead_height": "Forehead Height Factor",
    "drop_shadow": "Character Drop Shadow", "shadow_opacity": "Drop Shadow Opacity",
    "shadow_scale": "Drop Shadow Scale", "shadow_offset_y": "Drop Shadow Y Offset",
}

_CATEGORY_TABLE = (
    ("📐 Mechanics & Geometry", {"stiffness", "k", "rest_length", "coils", "coil_width", "arm_length", "arm2_length", "L1", "L2", "bob_radius", "bob2_radius", "n_masses", "end_len"}),
    ("⚡ Dynamics & Physical Forces", {"mass", "mass1", "mass2", "gravity", "damping", "c", "restitution", "vx", "vy", "angle", "angle2", "angle_vel", "angle2_vel"}),
    ("🔍 Optics & Refraction", {"focal_length", "thickness", "n2", "n_rays", "spacing", "max_length", "divergence", "max_bounces"}),
    ("🌊 Waves & Oscillations", {"amplitude", "wavelength", "speed", "sigma", "phase", "resolution", "ghost_alpha"}),
    ("✨ Particles & Trails", {"count", "emit_rate", "trail_len"}),
    ("👀 Eyes & Gaze Tracking", {"gaze_tracking", "gaze_x", "gaze_y", "eye_size", "pupil_size", "eye_spacing", "brow_y_offset", "brow_spacing", "show_eyeline"}),
    ("🤸 Character Kinematics & Posing", {"arm_l_angle", "arm_r_angle", "elbow_l_angle", "elbow_r_angle", "leg_l_angle", "leg_r_angle", "knee_l_angle", "knee_r_angle", "head_angle", "idle_breathing", "idle_speed"}),
    ("👔 Garments & Accessories", {"shirt_style_idx", "glasses", "glasses_style_idx", "glasses_scale", "glasses_width_scale", "glasses_height_scale", "glasses_color", "hat", "hat_style_idx", "hat_color", "bowtie", "bowtie_color", "tie", "tie_style_idx", "tie_color"}),
    ("🎭 Character & Identity", {"expression_idx", "preset_idx", "hair_style_idx", "face_shape_idx", "body_type_idx", "scale_factor", "height_factor", "width_factor", "limb_thickness", "arm_thickness", "face_width", "face_height", "jaw_width", "chin_length", "cheek_fullness", "forehead_height", "mouth_y_offset", "direction_back", "drop_shadow", "shadow_opacity", "shadow_scale", "shadow_offset_y"}),
)

_GEOM_KEYS = {
    "scale", "size", "w", "h", "points", "inner_ratio", "dot_radius", "pulse_size", "stand_w", "stand_h",
    "base_w", "base_h", "axis_thickness", "axis_width", "arrow_size", "tick_size", "tick_length",
    "tick_minor_length", "tick_thickness", "tick_width", "origin_dot_radius", "grid_thickness",
    "curve_thickness", "glow_thickness", "line_width", "stroke_width", "background_stroke_width",
    "pulse_thickness", "vert_radius", "x_scale", "y_scale", "axis_extend", "top_w", "bot_w",
    "stage_y_offset", "depth_y", "x_min", "x_max", "y_min", "y_max", "z_min", "z_max", "x_step", "y_step", "z_step",
}

_STYLE_KEYS = {
    "pad", "pad_x", "pad_y", "pad_bottom", "tray_h", "radius", "border_radius", "border_width", "alpha",
    "grid_alpha", "glow_alpha", "fill_opacity", "stroke_opacity", "face_alpha", "edge_alpha",
    "sheen_factor", "sheen_height", "sheen_alpha", "dash_length", "dash_gap", "bottom_pad",
}

_MOTION_3D_KEYS = {"pitch", "yaw", "roll", "fov", "pulse_speed", "rotation_speed", "rot_x_deg", "rot_y_deg", "rot_z_deg"}
_TYPO_KEYS = {"tick_font_size", "label_font_size", "font_size", "tick_label_offset"}

_NUMERIC_PRESETS: Dict[str, Tuple[float, float, float, str, bool]] = {
    "stiffness": (10.0, 1000.0, 10.0, "N/m", False), "k": (10.0, 1000.0, 10.0, "N/m", False),
    "rest_length": (20.0, 800.0, 10.0, "px", False), "coils": (2.0, 30.0, 1.0, "", True),
    "coil_width": (4.0, 80.0, 1.0, "px", False), "damping": (0.0, 2.0, 0.01, "", False),
    "c": (0.0, 50.0, 0.5, "", False), "mass": (0.1, 50.0, 0.1, "kg", False),
    "mass1": (0.1, 50.0, 0.1, "kg", False), "mass2": (0.1, 50.0, 0.1, "kg", False),
    "arm_length": (20.0, 600.0, 5.0, "px", False), "arm2_length": (0.0, 600.0, 5.0, "px", False),
    "L1": (20.0, 600.0, 5.0, "px", False), "L2": (0.0, 600.0, 5.0, "px", False),
    "angle": (-180.0, 180.0, 1.0, "°", False), "angle2": (-180.0, 180.0, 1.0, "°", False),
    "angle_vel": (-20.0, 20.0, 0.5, "rad/s", False), "angle2_vel": (-20.0, 20.0, 0.5, "rad/s", False),
    "bob_radius": (4.0, 60.0, 1.0, "px", True), "bob2_radius": (4.0, 60.0, 1.0, "px", True),
    "gravity": (0.0, 1000.0, 10.0, "px/s²", False), "vx": (-800.0, 800.0, 10.0, "px/s", False),
    "vy": (-800.0, 800.0, 10.0, "px/s", False), "restitution": (0.0, 1.0, 0.02, "", False),
    "trail_len": (0.0, 300.0, 5.0, "pts", True), "n_masses": (1.0, 15.0, 1.0, "", True),
    "end_len": (0.0, 100.0, 2.0, "px", False), "focal_length": (-600.0, 600.0, 10.0, "px", False),
    "thickness": (2.0, 100.0, 1.0, "px", False), "n2": (1.0, 3.0, 0.05, "", False),
    "n_rays": (1.0, 25.0, 2.0, "", True), "spacing": (4.0, 100.0, 2.0, "px", False),
    "max_length": (100.0, 2500.0, 50.0, "px", False), "divergence": (-45.0, 45.0, 1.0, "°", False),
    "max_bounces": (0.0, 20.0, 1.0, "", True), "amplitude": (0.0, 300.0, 5.0, "px", False),
    "wavelength": (20.0, 800.0, 10.0, "px", False), "speed": (-600.0, 600.0, 10.0, "px/s", False),
    "sigma": (20.0, 400.0, 5.0, "px", False), "phase": (0.0, 6.28, 0.05, "rad", False),
    "stroke": (0.5, 20.0, 0.5, "px", False), "ghost_alpha": (0.0, 255.0, 5.0, "", True),
    "resolution": (50.0, 800.0, 10.0, "pts", True), "count": (5.0, 300.0, 5.0, "", True),
    "emit_rate": (5.0, 300.0, 5.0, "/s", False), "scale_factor": (50.0, 800.0, 10.0, "px", True),
    "arm_l_angle": (-180.0, 180.0, 1.0, "°", False), "arm_r_angle": (-180.0, 180.0, 1.0, "°", False),
    "elbow_l_angle": (-180.0, 180.0, 1.0, "°", False), "elbow_r_angle": (-180.0, 180.0, 1.0, "°", False),
    "leg_l_angle": (-90.0, 180.0, 1.0, "°", False), "leg_r_angle": (-90.0, 180.0, 1.0, "°", False),
    "knee_l_angle": (0.0, 180.0, 1.0, "°", False), "knee_r_angle": (0.0, 180.0, 1.0, "°", False),
    "head_angle": (-90.0, 90.0, 1.0, "°", False), "idle_speed": (0.0, 3.0, 0.1, "×", False),
    "expression_idx": (0.0, 5.0, 1.0, "", True), "preset_idx": (0.0, 12.0, 1.0, "", True),
    "hair_style_idx": (0.0, 9.0, 1.0, "", True), "face_shape_idx": (0.0, 4.0, 1.0, "", True),
    "body_type_idx": (0.0, 4.0, 1.0, "", True), "shirt_style_idx": (0.0, 4.0, 1.0, "", True),
    "glasses_style_idx": (0.0, 3.0, 1.0, "", True), "hat_style_idx": (0.0, 2.0, 1.0, "", True),
    "tie_style_idx": (0.0, 0.0, 1.0, "", True), "glasses_scale": (0.5, 2.5, 0.05, "×", False),
    "glasses_width_scale": (0.5, 2.5, 0.05, "×", False), "glasses_height_scale": (0.5, 2.5, 0.05, "×", False),
    "mouth_y_offset": (-0.2, 0.2, 0.01, "", False), "shadow_opacity": (0.0, 1.0, 0.05, "", False),
    "shadow_scale": (0.2, 3.0, 0.05, "×", False), "shadow_offset_y": (-100.0, 100.0, 1.0, "px", False),
    "gaze_x": (-25.0, 25.0, 0.5, "px", False), "gaze_y": (-25.0, 25.0, 0.5, "px", False),
    "height_factor": (0.5, 2.5, 0.05, "", False), "width_factor": (0.5, 2.5, 0.05, "", False),
    "limb_thickness": (0.4, 2.5, 0.05, "", False), "arm_thickness": (0.4, 2.5, 0.05, "", False),
    "eye_size": (0.4, 2.5, 0.05, "×", False), "pupil_size": (0.4, 2.5, 0.05, "×", False),
    "eye_spacing": (0.5, 2.5, 0.05, "×", False), "brow_spacing": (0.5, 2.5, 0.05, "×", False),
    "brow_y_offset": (-0.3, 0.3, 0.01, "", False), "face_width": (0.5, 2.0, 0.05, "", False),
    "face_height": (0.5, 2.0, 0.05, "", False), "jaw_width": (0.6, 1.6, 0.05, "", False),
    "chin_length": (0.6, 1.6, 0.05, "", False), "cheek_fullness": (0.6, 1.6, 0.05, "", False),
    "forehead_height": (0.6, 1.6, 0.05, "", False), "scale": (0.1, 5.0, 0.05, "×", False),
    "alpha": (0.0, 255.0, 1.0, "", True), "w": (20.0, 1600.0, 5.0, "px", True),
    "h": (20.0, 1000.0, 5.0, "px", True), "size": (10.0, 320.0, 2.0, "px", True),
    "radius": (0.0, 50.0, 1.0, "px", True), "border_radius": (0.0, 50.0, 1.0, "px", True),
    "border_width": (0.5, 10.0, 0.5, "px", False), "pad": (0.0, 100.0, 1.0, "px", True),
    "pad_x": (0.0, 100.0, 1.0, "px", True), "pad_y": (0.0, 100.0, 1.0, "px", True),
    "pad_bottom": (0.0, 120.0, 1.0, "px", True), "tray_h": (2.0, 60.0, 1.0, "px", True),
    "stand_w": (20.0, 600.0, 5.0, "px", True), "stand_h": (5.0, 250.0, 2.0, "px", True),
    "base_w": (20.0, 700.0, 5.0, "px", True), "base_h": (5.0, 150.0, 2.0, "px", True),
    "pitch": (-180.0, 180.0, 1.0, "°", False), "yaw": (-180.0, 180.0, 1.0, "°", False),
    "roll": (-180.0, 180.0, 1.0, "°", False), "fov": (100.0, 1000.0, 10.0, "px", True),
    "points": (3.0, 16.0, 1.0, "", True), "inner_ratio": (0.1, 0.9, 0.02, "", False),
    "dot_radius": (1.0, 32.0, 1.0, "px", True), "pulse_size": (4.0, 64.0, 1.0, "px", True),
    "pulse_speed": (0.1, 5.0, 0.1, "×", False), "pulse_thickness": (0.5, 8.0, 0.5, "px", False),
    "rotation_speed": (0.1, 5.0, 0.1, "×", False), "axis_thickness": (0.5, 12.0, 0.5, "px", False),
    "axis_width": (0.5, 12.0, 0.5, "px", False), "axis_extend": (0.0, 200.0, 5.0, "px", True),
    "arrow_size": (4.0, 32.0, 1.0, "px", True), "tick_size": (1.0, 30.0, 1.0, "px", True),
    "tick_length": (1.0, 40.0, 1.0, "px", True), "tick_minor_length": (1.0, 25.0, 1.0, "px", True),
    "tick_thickness": (0.5, 8.0, 0.5, "px", False), "tick_width": (0.5, 8.0, 0.5, "px", False),
    "tick_font_size": (8.0, 48.0, 1.0, "pt", True), "tick_label_offset": (2.0, 60.0, 1.0, "px", True),
    "origin_dot_radius": (1.0, 24.0, 1.0, "px", True), "grid_alpha": (0.0, 255.0, 5.0, "", True),
    "grid_thickness": (0.5, 6.0, 0.5, "px", False), "curve_thickness": (0.5, 16.0, 0.5, "px", False),
    "line_width": (0.5, 16.0, 0.5, "px", False), "stroke_width": (0.5, 20.0, 0.5, "px", False),
    "glow_alpha": (0.0, 255.0, 5.0, "", True), "glow_thickness": (1.0, 32.0, 1.0, "px", False),
    "x_scale": (10.0, 200.0, 2.0, "px", True), "y_scale": (10.0, 200.0, 2.0, "px", True),
    "x_min": (-50.0, 50.0, 0.5, "", False), "x_max": (-50.0, 100.0, 0.5, "", False),
    "y_min": (-50.0, 50.0, 0.5, "", False), "y_max": (-50.0, 100.0, 0.5, "", False),
    "z_min": (-50.0, 50.0, 0.5, "", False), "z_max": (-50.0, 100.0, 0.5, "", False),
    "x_step": (0.1, 20.0, 0.5, "", False), "y_step": (0.1, 20.0, 0.5, "", False),
    "z_step": (0.1, 20.0, 0.5, "", False), "fill_opacity": (0.0, 1.0, 0.05, "", False),
    "stroke_opacity": (0.0, 1.0, 0.05, "", False), "face_alpha": (0.0, 255.0, 5.0, "", True),
    "edge_alpha": (0.0, 255.0, 5.0, "", True), "vert_radius": (1.0, 16.0, 1.0, "px", True),
    "sheen_factor": (0.0, 1.0, 0.05, "", False), "sheen_height": (2.0, 80.0, 2.0, "px", True),
    "sheen_alpha": (0.0, 255.0, 5.0, "", True), "dash_length": (2.0, 60.0, 2.0, "px", True),
    "dash_gap": (2.0, 40.0, 2.0, "px", True), "stage_y_offset": (-200.0, 400.0, 5.0, "px", True),
    "depth_y": (50.0, 500.0, 10.0, "px", True), "top_w": (200.0, 1200.0, 20.0, "px", True),
    "bot_w": (400.0, 1920.0, 20.0, "px", True), "bottom_pad": (0.0, 200.0, 5.0, "px", True),
}

CHARACTER_ENUM_MAPS: Dict[str, Dict[int, str]] = {
    "preset_idx": {0: "default", 1: "software_eng", 2: "scientist", 3: "businessman", 4: "athlete", 5: "student", 6: "child", 7: "punk", 8: "gentleman", 9: "casual", 10: "aviator", 11: "woman_leader", 12: "classic_man"},
    "expression_idx": {0: "NEUTRAL", 1: "HAPPY", 2: "SAD", 3: "SURPRISED", 4: "ANGRY", 5: "THINKING"},
    "hair_style_idx": {0: "BALD", 1: "SHORT", 2: "MEDIUM", 3: "LONG", 4: "MOHAWK", 5: "BUN", 6: "SPIKY", 7: "SIDE_PART"},
    "face_shape_idx": {0: "OVAL", 1: "ROUND", 2: "SQUARE", 3: "DIAMOND", 4: "HEART"},
    "body_type_idx": {0: "AVERAGE", 1: "SLIM", 2: "STOCKY", 3: "CHILD", 4: "TALL"},
    "shirt_style_idx": {0: "T_SHIRT", 1: "DRESS_SHIRT", 2: "HOODIE", 3: "TANK_TOP", 4: "SUIT"},
    "glasses_style_idx": {0: "Round", 1: "Square", 2: "Rounded Sq", 3: "Aviator"},
    "hat_style_idx": {0: "Cap", 1: "Beanie", 2: "Top Hat"},
    "tie_style_idx": {0: "Classic"},
}


def is_color_param(key: str, val: Any, default: Any) -> bool:
    """Checks whether a parameter represents an RGB or RGBA color."""
    for candidate in (val, default):
        if isinstance(candidate, (tuple, list)) and len(candidate) in (3, 4) and all(isinstance(v, (int, float)) for v in candidate):
            return True
    return key.endswith("_color") or key.startswith("c_") or key in _COLOR_KEYS


def is_bool_param(key: str, val: Any, default: Any) -> bool:
    """Checks whether a parameter represents a boolean flag or toggle."""
    return isinstance(val, bool) or isinstance(default, bool) or key.startswith(("show_", "is_", "has_", "enable_")) or key in _BOOL_KEYS


def is_numeric_param(key: str, val: Any, default: Any) -> bool:
    """Checks whether a parameter represents a valid numeric property."""
    del key
    return (isinstance(val, (int, float)) and not isinstance(val, bool)) or (isinstance(default, (int, float)) and not isinstance(default, bool))


def format_label(key: str) -> str:
    """Provides a human-friendly display label for a parameter key."""
    return _CUSTOM_LABELS.get(key) or key.replace("_", " ").title()


def get_category_for_param(key: str, ctrl_type: str) -> str:
    """Groups properties into organized visual inspector sections."""
    for category, keys in _CATEGORY_TABLE:
        if key in keys:
            return category
    if ctrl_type == "color":
        return "🎨 Colors & Appearance"
    if ctrl_type == "bool":
        return "🚀 Feature Toggles"
    if key in _GEOM_KEYS:
        return "📐 Geometry & Dimensions"
    if key in _STYLE_KEYS:
        return "🪵 Layout & Styling"
    if key in _MOTION_3D_KEYS:
        return "🔄 3D Perspective & Motion"
    if key in _TYPO_KEYS:
        return "🔤 Typography & Labels"
    return "⚙️ Parameters"


def get_numeric_bounds(key: str, curr_val: float, default_val: float) -> Tuple[float, float, float, str, bool]:
    """Returns (min_val, max_val, step, unit, is_int) for numeric parameters."""
    if key in _NUMERIC_PRESETS:
        return _NUMERIC_PRESETS[key]
    val_f = float(curr_val if curr_val is not None else default_val)
    is_int = isinstance(default_val, int) and not isinstance(default_val, bool)
    if val_f >= 0:
        max_v = max(100.0, val_f * 2.5) if val_f > 0 else 100.0
        return (0.0, max_v, 1.0 if (val_f >= 5 or is_int) else 0.05, "", is_int)
    return (val_f * 2.0 - 10.0, abs(val_f) * 2.0 + 10.0, 1.0 if is_int else 0.1, "", is_int)
