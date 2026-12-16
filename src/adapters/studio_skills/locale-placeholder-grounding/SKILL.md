---
name: locale-placeholder-grounding
description: Placeholder token preservation, beat word pacing, phonetic glossary, and script direction rules for LocaleTranslator.
---
# Locale Placeholder Grounding Guidelines

- Keep EVERY `X1000X` placeholder token **verbatim** (exact uppercase spelling, never translated, expanded, or omitted — even when `locale=en-US`).
- Populate every key from `string_keys` inside `strings` and every beat ID from `beat_ids` inside `narration_beats`.
- Keep each narration beat concise (`<= 25` words per beat) so total spoken audio stays `<= 38s`.
- Emit `phonetic_glossary` entries with accurate `tts_hint` pronunciations for technical terms when targeting non-en-US locales.
- Preserve script direction (`LTR` or `RTL`) naturally without modifying uppercase `X1000X` placeholder tokens.
