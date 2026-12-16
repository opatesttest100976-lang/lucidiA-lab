"""Typed Studio sub-agent skill registry live-synced to `lucidia_manim_kit`.

Provides compact, role-specific `SkillCard` bundles derived from live
`inspect.signature` inspection so prompt guidance never drifts from runtime APIs.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

import lucidia_manim_kit
from src.curation.locale_policy import LocaleFontProfile
from src.curation.synthesis_brief import SynthesisBrief
from src.studio.locale_pack import LocalizedScriptPack
from src.studio.model_routing import NodeRole
from src.studio.models import AspectProfile, SceneBlueprint, VisualStyle

_STRICT_CONFIG = ConfigDict(extra="forbid", frozen=True)
_KIT_NAMES = (
    "load_scene_workspace",
    "safe_text",
    "code_card",
    "architecture_dag",
    "dim_and_reveal_tex",
    "attribution_footer",
)


# Immutable role-scoped skill card injected progressively into sub-agent instructions.
class SkillCard(BaseModel):
    """Structured skill card pairing live API signatures with invariant rules."""

    model_config = _STRICT_CONFIG
    skill_id: str
    role: NodeRole
    title: str
    api_signatures: tuple[str, ...] = ()
    rules: tuple[str, ...]
    snippet: str = ""


# Compact factory preventing repeated verbose `SkillCard(...)` field assignments.
def _card(
    sid: str, role: NodeRole, title: str, *rules: str, apis: tuple[str, ...] = (), snippet: str = ""
) -> SkillCard:
    """Construct a frozen `SkillCard` concisely without repeating boilerplate.

    Args:
        sid: Unique skill card identifier.
        role: Target `NodeRole` owning this skill.
        title: Human-readable card title.
        *rules: Mandatory rules enforced for the role.
        apis: Optional tuple of live callable signature strings.
        snippet: Optional skeleton import block.

    Returns:
        Frozen `SkillCard` instance.
    """
    return SkillCard(
        skill_id=sid, role=role, title=title, api_signatures=apis, rules=rules, snippet=snippet
    )


# Introspect live signatures directly from `lucidia_manim_kit` so docs never drift.
def get_manim_kit_signatures() -> dict[str, str]:
    """Return live signature strings for `lucidia_manim_kit` scene primitives.

    Returns:
        Mapping from dotted symbol name to exact `name(signature)` string.
    """
    # Resolve runtime kit functions and clock/string methods via live reflection.
    targets: dict[str, object] = {n: getattr(lucidia_manim_kit, n) for n in _KIT_NAMES}
    targets["BeatClock.spend"] = lucidia_manim_kit.BeatClock.spend
    targets["BeatClock.remaining"] = lucidia_manim_kit.BeatClock.remaining
    targets["LocaleStringTable.get"] = lucidia_manim_kit.LocaleStringTable.get
    return {name: f"{name}{inspect.signature(fn)}" for name, fn in targets.items()}  # type: ignore[arg-type]


# Select storyboard architect skills based on style, aspect ratio, and protected terms.
def select_blueprint_skills(
    brief: SynthesisBrief, visual_style: VisualStyle, aspect_profile: AspectProfile
) -> tuple[SkillCard, ...]:
    """Select progressive `SkillCard` entries for `BlueprintArchitect`.

    Args:
        brief: Source `SynthesisBrief` supplying protected terms and format intent.
        visual_style: Selected visual rendering backend.
        aspect_profile: Target video aspect ratio (`16:9` or `9:16`).

    Returns:
        Ordered tuple of applicable `SkillCard` entries.
    """
    r = NodeRole.BLUEPRINT_ARCHITECT
    terms = list(brief.preserved_tech_terms)
    manim = visual_style == VisualStyle.MANIM_TECHNICAL
    # Core cards cover workspace loading, beat pacing clock, safe_text, and color policy.
    cards = [
        _card(
            "bp_pacing_budget",
            r,
            "Pacing & Terms",
            "Use 3-4 tight beats with target_duration_seconds in [18.0, 35.0] (<60s render).",
            "Use unique dot-namespaced string_keys (e.g. 'beat1.title').",
            f"Reference ALL preserved_tech_terms {terms} across beats[*].visual_intent.",
        ),
        _card(
            "bp_manim_grammar" if manim else "bp_web_motion_grammar",
            r,
            "Visual Structure",
            "1 focal visual per beat inside a 4% safe zone."
            if manim
            else "Keep Canvas/Remotion beat choreography offline and declarative.",
        ),
    ]
    # Append portrait 9:16 layout constraint only for vertical short-form outputs.
    if aspect_profile == AspectProfile.PORTRAIT_9X16:
        cards.append(
            _card("bp_portrait_9x16", r, "9:16 Framing", "Stack cleanly inside 9:16 bounds.")
        )
    return tuple(cards)


# Select localization skills tailored to target locale, script direction, and term tokens.
def select_translator_skills(
    brief: SynthesisBrief, blueprint: SceneBlueprint, font_profile: LocaleFontProfile
) -> tuple[SkillCard, ...]:
    """Select progressive `SkillCard` entries for `LocaleTranslator`.

    Args:
        brief: Source `SynthesisBrief` carrying protected technical terms.
        blueprint: Language-neutral `SceneBlueprint` defining beats and keys.
        font_profile: Target locale font and script direction policy.

    Returns:
        Ordered tuple of applicable `SkillCard` entries.
    """
    del brief, blueprint
    r = NodeRole.LOCALE_TRANSLATOR
    # Core cards cover workspace loading, beat pacing clock, safe_text, and color policy.
    cards = [
        _card(
            "loc_placeholder_and_pacing",
            r,
            "Placeholders & Pacing",
            "Keep EVERY X1000X token verbatim (uppercase, never translated, even for en-US).",
            "Keep each beat in narration_beats <= 25 words so total audio stays <= 38s.",
        )
    ]
    # Attach phonetic glossary and RTL script rules only when non-en-US or RTL.
    if font_profile.locale != "en-US" or font_profile.direction == "RTL":
        cards.append(
            _card(
                "loc_phonetic_and_rtl",
                r,
                "Phonetic & Direction",
                "Emit phonetic_glossary tts_hint hints for tech jargon.",
                f"Preserve {font_profile.direction} flow without altering X1000X tokens.",
            )
        )
    return tuple(cards)


# Select SceneCoder skills progressively from live kit signatures and beat flags.
def select_scene_coder_skills(
    blueprint: SceneBlueprint, script_pack: LocalizedScriptPack, *, has_repair: bool = False
) -> tuple[SkillCard, ...]:
    """Select progressive `SkillCard` entries for `SceneCoder`.

    Args:
        blueprint: Storyboard blueprint declaring visual style and beat assets.
        script_pack: Localized script pack determining RTL directionality.
        has_repair: Whether prior source or repair feedback is being repaired.

    Returns:
        Ordered tuple of applicable `SkillCard` entries.
    """
    r = NodeRole.SCENE_CODER_INITIAL
    # Web Canvas/Remotion scenes get an isolated offline-JS card with zero Manim bloat.
    if blueprint.visual_style != VisualStyle.MANIM_TECHNICAL:
        return (
            _card("web_cleanroom_motion", r, "Offline Web", "Zero fetch/WebSocket/process.env."),
        )
    s = get_manim_kit_signatures()
    snip = (
        "from manim import Arrow, Create, DOWN, FadeIn, FadeOut, Group, LEFT, Line, RIGHT, "
        "Rectangle, RoundedRectangle, Scene, UP, Write\nfrom lucidia_manim_kit import "
        "architecture_dag, attribution_footer, code_card, dim_and_reveal_tex, "
        "load_scene_workspace, safe_text"
    )
    # Core cards cover workspace loading, beat pacing clock, safe_text, and color policy.
    cards = [
        _card(
            "manim_core_workspace",
            r,
            "Sandbox & Clock",
            "Never write bare `typing = typing` or `__future__ = __future__`.",
            "Scene `self` ONLY has add, play, wait, remove (NEVER self.mobject/rectangle).",
            "Pin attribution_footer(...) with self.add(footer) at t=0.",
            "Pace via clock.spend(...) + subtle motion; finish with clock.remaining().",
            apis=(
                s["load_scene_workspace"],
                s["attribution_footer"],
                s["BeatClock.spend"],
                s["BeatClock.remaining"],
                s["LocaleStringTable.get"],
            ),
            snippet=snip,
        ),
        _card(
            "manim_text_and_diagrams",
            r,
            "Text, DAGs & Colors",
            "NEVER call raw Text(...) or BLUE/WHITE/RED; use hex colors like '#38BDF8'.",
            "Use Group(...) (never VGroup) and fetch labels via strings.get('<key>').",
            apis=(s["safe_text"], s["architecture_dag"]),
        ),
    ]
    # Progressively inject code, math, RTL, and surgical-repair cards only when needed.
    if any(b.code_snippet for b in blueprint.beats):
        cards.append(
            _card(
                "manim_code_card",
                r,
                "Code Card",
                "Use code_card(code, layout=layout, font_profile=font).",
                apis=(s["code_card"],),
            )
        )
    if any(b.math_tex for b in blueprint.beats):
        cards.append(
            _card(
                "manim_math_tex",
                r,
                "MathTex",
                "Use dim_and_reveal_tex(tex_lines, layout=layout).",
                apis=(s["dim_and_reveal_tex"],),
            )
        )
    if script_pack.script_direction == "RTL":
        cards.append(_card("manim_rtl_layout", r, "RTL", "Pass wrap_chars=28 to safe_text(...)."))
    if has_repair:
        cards.append(
            _card(
                "manim_surgical_repair",
                NodeRole.SCENE_CODER_ESCALATION,
                "Surgical Repair",
                "Fix every [L<n>] error against `numbered_prior_source` in one pass.",
            )
        )
    return tuple(cards)


# Select Zero-History Gate B rubric skills aligned to aspect profile and text direction.
def select_vision_critic_skills(
    blueprint: SceneBlueprint, font_profile: LocaleFontProfile
) -> tuple[SkillCard, ...]:
    """Select Zero-History Gate B visual rubric skills.

    Args:
        blueprint: Storyboard blueprint defining expected aspect and beats.
        font_profile: Expected locale script direction and font policy.

    Returns:
        Tuple containing the Gate B visual inspection `SkillCard`.
    """
    return (
        _card(
            "vision_zero_history_rubric",
            NodeRole.VISION_CRITIC_GATE_B,
            "Gate B Rubric",
            f"Check 4% safe borders for {blueprint.aspect_profile.value}.",
            f"Check {font_profile.direction} {font_profile.font_family} text & CC-BY footer.",
        ),
    )


# Render SkillCard tuples into a compact, deterministic prompt block.
def format_skill_cards(cards: Sequence[SkillCard]) -> str:
    """Serialize selected `SkillCard` entries into compact system-instruction text.

    Args:
        cards: Ordered sequence of role-appropriate `SkillCard` items.

    Returns:
        Newline-separated compact skill specification block.
    """
    lines: list[str] = []
    # Emit one compact block per selected skill card without extraneous blank lines.
    for c in cards:
        head = [f"[SKILL:{c.skill_id}] {c.title}"]
        if c.api_signatures:
            head.append("APIs: " + "; ".join(c.api_signatures))
        if c.rules:
            head.append("Rules: " + " ".join(c.rules))
        block = " | ".join(head)
        lines.append(f"{block}\nImports:\n{c.snippet}" if c.snippet else block)
    return "\n".join(lines)


# Sorted package exports required by Ruff RUF022.
__all__ = [
    "SkillCard",
    "format_skill_cards",
    "get_manim_kit_signatures",
    "select_blueprint_skills",
    "select_scene_coder_skills",
    "select_translator_skills",
    "select_vision_critic_skills",
]
