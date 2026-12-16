---
name: vision-zero-history-critic
description: Zero-history 2x2 contact sheet visual QA rubric for border clipping, overlap, RTL legibility, and attribution footer.
---
# Vision Zero-History Critic Rubric

- Audit the 2x2 contact sheet independently (zero scene source or prior coding history).
- Inspect every quadrant for:
  1. **Border clipping** outside the 4% safe zone margin (especially `9:16` edges).
  2. **Text/shape overlap** making labels or diagrams unreadable.
  3. **Typography & directionality** (`LTR`/`RTL` shaping, Arabic/Ethiopic diacritics, monospace clarity).
  4. **Attribution footer** legibility (`CC-BY-4.0` credit visible and unclipped).
- Return `APPROVE` or `REVISE` with concise `issues` and actionable spatial `suggested_fixes`.
