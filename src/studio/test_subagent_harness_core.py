"""Co-located hermetic unit tests for `subagent_skills`."""

from __future__ import annotations

import inspect

import lucidia_manim_kit
from src.studio.models import AspectProfile, SceneBeatSpec, SceneBlueprint, VisualStyle
from src.studio.subagent_skills import (
    format_skill_cards,
    get_manim_kit_signatures,
    select_scene_coder_skills,
)
from src.studio.test_studio_core import _make_sample_brief, _make_script_pack


# Verify skill signatures sync directly from live `lucidia_manim_kit` callables.
def test_skill_registry_live_signatures_and_progressive_cards() -> None:
    """Confirm `get_manim_kit_signatures()` matches live kit callables and conditional cards."""
    sigs = get_manim_kit_signatures()
    assert sigs["safe_text"] == f"safe_text{inspect.signature(lucidia_manim_kit.safe_text)}"
    assert (
        sigs["BeatClock.spend"]
        == f"BeatClock.spend{inspect.signature(lucidia_manim_kit.BeatClock.spend)}"
    )
    # Plain LTR beat without code/math omits specialized cards.
    brief = _make_sample_brief()
    plain_bp = SceneBlueprint(
        brief_id=brief.brief_id,
        scene_id="s-plain",
        visual_style=VisualStyle.MANIM_TECHNICAL,
        aspect_profile=AspectProfile.LANDSCAPE_16X9,
        beats=(SceneBeatSpec(beat_id="b1", string_keys=("hook.title",), visual_intent="DAG"),),
        target_duration_seconds=20.0,
    )
    fr_pack = _make_script_pack("fr-FR")
    ids_plain = {c.skill_id for c in select_scene_coder_skills(plain_bp, fr_pack)}
    assert "manim_core_workspace" in ids_plain
    assert {"manim_code_card", "manim_math_tex", "manim_rtl_layout"} & ids_plain == set()

    # Code, math, RTL, and repair flags unlock progressive skill cards cleanly.
    rich_bp = plain_bp.model_copy(
        update={
            "beats": (
                SceneBeatSpec(
                    beat_id="b1",
                    string_keys=("hook.title",),
                    visual_intent="Code+TeX",
                    code_snippet="x = 1",
                    math_tex="E = mc^2",
                ),
            )
        }
    )
    cards = select_scene_coder_skills(rich_bp, _make_script_pack("ar-MA"), has_repair=True)
    expected = {"manim_code_card", "manim_math_tex", "manim_rtl_layout", "manim_surgical_repair"}
    assert expected <= {c.skill_id for c in cards}
    assert "[SKILL:manim_core_workspace]" in format_skill_cards(cards)
