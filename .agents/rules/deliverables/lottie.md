# Lottie JSON & dotLottie Micro-Animation Rules

## Scope & Purpose
Applies when generating lightweight, high-performance vector micro-animations for mobile apps (iOS/Android), web UIs (React/Vue/Webflow), and design systems in `clients/<client_name>/lottie/`.

## Architecture Contract
1. **Module Import**: Use `LottieProject` or ready-made templates from `engine.lottie`:
   ```python
   from engine.lottie import LottieProject, create_success_checkmark, create_loading_spinner
   ```
2. **Export Targets**:
   - Bodymovin JSON: `project.save("animation.json")`
   - dotLottie 2.0 Archive: `project.save_dotlottie("animation.lottie")` (Compressed ZIP archive, typically < 10 KB)
   - Interactive HTML Preview: `project.export_preview_html("preview.html")`
3. **Key Capabilities**:
   - Shape primitives: Rectangles, rounded corners, circles/ellipses, and arbitrary SVG path parsing (`layer.add_svg_path(d)`).
   - Dynamic Trim Paths (`add_trim_path(start, end, offset)`): Line draw-on, circular stroke filling, write-on animations.
   - Smooth Easing: `linear`, `easeIn`, `easeOut`, `easeInOut`, `spring`, `bounce`.
   - Complex Repeaters: Multiply shapes radially or linearly with progressive scaling/rotation.

## Curated Micro-Animation Templates
- `create_success_checkmark(size=300)`: Interactive payment / form submission completion.
- `create_loading_spinner(size=300)`: Dual-arc rotating loader with breathing scale.
- `create_pulse_ring_badge(size=300)`: Notification dot with expanding radar waves.
- `create_warning_attention(size=300)`: Warning triangle with pulsing exclamation mark.

## Declarative Spec Path (AI Agents)
Generate animations via declarative JSON/YAML:
```json
{
  "deliverable": "lottie",
  "template": "success_checkmark",
  "size": 300,
  "dotlottie": true
}
```
Or define custom keyframed shape compositions:
```json
{
  "deliverable": "lottie",
  "name": "HeartPulse",
  "width": 300,
  "height": 300,
  "fps": 60,
  "duration_frames": 60,
  "layers": [
    {
      "name": "Circle",
      "position": [150, 150],
      "shapes": [{"type": "circle", "radius": 60, "fill": [255, 60, 90]}],
      "animate_scale": [[0, [80, 80]], [30, [110, 110]], [60, [80, 80]]]
    }
  ],
  "dotlottie": true
}
```
Compile via: `python -m engine.agents.spec_compiler spec.json -o heart.lottie`

