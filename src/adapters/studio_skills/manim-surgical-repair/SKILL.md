---
name: manim-surgical-repair
description: Line-numbered surgical patching workflow for Manim static lint, render traceback, Gate A, and Gate B failures.
metadata:
  adk_additional_tools:
    - lint_manim_scene
---
# Manim Surgical Repair Protocol

- Inspect `numbered_prior_source` line numbers alongside `[PREFLIGHT_LINT_FAILED]`, Manim traceback, Gate A, or Gate B diagnostics.
- Patch **only** the failing lines cited in feedback instead of rewriting unrelated working beats or workspace setup.
- Replace undefined constants (`BLUE`/`WHITE`/`RED`), invalid `self.*` attrs (`self.rectangle`/`self.mobject`), or bad keyword arguments using `lucidia_manim_kit` signatures.
- Call `lint_manim_scene(source_code=...)` to verify zero remaining AST/signature errors before submitting via `set_model_response`.
