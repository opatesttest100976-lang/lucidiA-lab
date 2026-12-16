---
name: manim-code-and-math
description: Clean-room code_card, architecture_dag, and dim_and_reveal_tex patterns for technical code and LaTeX beats.
---
# Manim Code & Math Patterns

- Render code blocks via `code_card(code, layout=layout, font_profile=font)` — keep snippets concise so lines stay inside the 4% safe zone.
- Render node/edge flows via `architecture_dag(nodes, edges, layout=layout, font_profile=font)`.
- Render step-by-step equations via `dim_and_reveal_tex(equations, layout=layout)` rather than raw multi-line `Tex`/`MathTex` positioning.
- Always compose heterogenous kit mobjects with `Group(...)` (never `VGroup(...)`) before applying transforms or fades.
