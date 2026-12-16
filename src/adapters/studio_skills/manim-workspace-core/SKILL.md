---
name: manim-workspace-core
description: Sandbox-safe Manim CE v0.20+ imports, load_scene_workspace skeleton, BeatClock pacing, and live kit signature lookup.
metadata:
  adk_additional_tools:
    - lint_manim_scene
---
# Manim Workspace Core Rules

- **Allowed imports ONLY**: `manim`, `lucidia_manim_kit`, `math`, `numpy`, `typing`, `__future__`. NEVER import `os`, `sys`, `json`, `pathlib`, `src` or call forbidden builtins.
- Fetch live `lucidia_manim_kit` signatures first when needed via `load_skill_resource(skill_name="manim-workspace-core", file_path="references/live_kit_signatures.md")`.
- Use the workspace skeleton inside `construct(self)`:
  - `layout, clock, strings, font = load_scene_workspace("<locale>", aspect="<aspect>")`
  - Render on-screen copy only via `safe_text(strings.get("<key>"), font_profile=font, ...)` and `attribution_footer(...)`.
  - Use `Group(...)` (never `VGroup` for mixed mobjects), advance timing via `clock.spend(...)`, and finish with `if clock.remaining() > 0.05: self.wait(clock.remaining())`.
- `Scene` (`self`) ONLY exposes `self.add`, `self.play`, `self.wait`, `self.remove` (never `self.mobject`, `self.rectangle`, `self.box`, `self.text`, or raw `Text`).
- Pass explicit hex colors (`'#38BDF8'`, `'#F8FAFC'`) rather than unimported Manim color names.
- Pre-verify candidate code with `lint_manim_scene(source_code=...)` before calling `set_model_response`.
