"""ADK `BaseLlm` transport bridge and native `SkillToolset` loader for Studio agents.

Isolates `StudioTransportAdkLlm` (`BaseLlm` + `GemmaFunctionCallingMixin` wrapper
over `StudioJsonTransport`) and `google.adk.skills.load_skills_from_dir` catalog
loading with live `lucidia_manim_kit` signature attachment.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import AsyncGenerator, Callable, Sequence
from functools import lru_cache
from pathlib import Path

from google.adk.models._capabilities import LlmCapabilities
from google.adk.models.base_llm import BaseLlm
from google.adk.models.gemma_llm import GemmaFunctionCallingMixin
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.skills import Skill, load_skills_from_dir
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.skill_toolset import (
    SkillDiscoveryMode,
    SkillLifecycleConfig,
    SkillLifecycleMode,
    SkillToolset,
)
from google.genai import types as genai_types
from pydantic import PrivateAttr

import lucidia_manim_kit
from src.adapters.gemini_triage_adapter import RawLlmResponse
from src.adapters.studio_json_transport import StudioJsonTransport
from src.studio.model_routing import ModelEndpointSpec, NodeRole

# Locate bundled AgentSkills SKILL.md directories shipped under src/adapters/.
_SKILLS_DIR = Path(__file__).resolve().parent / "studio_skills"


# Inspect lucidia_manim_kit exports dynamically so L3 reference docs never drift.
@lru_cache(maxsize=1)
def build_live_kit_signatures_md() -> str:
    """Render live Python call signatures from `lucidia_manim_kit.__all__`.

    Returns:
        Markdown document listing every public kit symbol and its live signature.
    """
    lines = ["# Live lucidia_manim_kit API Signatures", ""]
    for name in lucidia_manim_kit.__all__:
        obj = getattr(lucidia_manim_kit, name)
        if inspect.isfunction(obj) or inspect.isclass(obj):
            lines.append(f"- `{name}{inspect.signature(obj)}`")
    return "\n".join(lines) + "\n"


# Cache parsed SKILL.md bundles with attached live Manim kit signature references.
@lru_cache(maxsize=1)
def load_studio_skills() -> dict[str, Skill]:
    """Load AgentSkills `SKILL.md` manifests via ADK and attach L3 kit references.

    Returns:
        Mapping from kebab-case skill name to validated ADK `Skill` instance.
    """
    skills = {skill.name: skill for skill in load_skills_from_dir(_SKILLS_DIR)}
    if "manim-workspace-core" in skills:
        core = skills["manim-workspace-core"]
        refs = {
            **core.resources.references,
            "live_kit_signatures.md": build_live_kit_signatures_md(),
        }
        skills["manim-workspace-core"] = core.model_copy(
            update={"resources": core.resources.model_copy(update={"references": refs})}
        )
    return skills


# Build an ADK SkillToolset scoped cleanly to the active sub-agent role and context.
def build_role_skill_toolset(
    role: NodeRole,
    *,
    has_code_or_math: bool = False,
    has_repair: bool = False,
    additional_tools: Sequence[BaseTool] = (),
) -> SkillToolset:
    """Construct a role-scoped ADK `SkillToolset` with eager discovery and ephemeral lifecycle.

    Args:
        role: Active Studio workflow `NodeRole`.
        has_code_or_math: True when SceneCoder beats include `code_snippet` or `math_tex`.
        has_repair: True when SceneCoder runs on a repair attempt with prior source/feedback.
        additional_tools: Tools gated behind skill `adk_additional_tools` activation.

    Returns:
        Configured ADK `SkillToolset` instance.
    """
    catalog = load_studio_skills()
    static_roles = {
        NodeRole.BLUEPRINT_ARCHITECT: ["blueprint-storyboarding"],
        NodeRole.LOCALE_TRANSLATOR: ["locale-placeholder-grounding"],
        NodeRole.VISION_CRITIC_GATE_B: ["vision-zero-history-critic"],
    }
    if role in static_roles:
        names = static_roles[role]
    else:
        names = ["manim-workspace-core"]
        if has_code_or_math:
            names.append("manim-code-and-math")
        # Include repair skill on coder roles so pre-Manim lint callbacks can load it on demand.
        if has_repair or role in {NodeRole.SCENE_CODER_INITIAL, NodeRole.SCENE_CODER_ESCALATION}:
            names.append("manim-surgical-repair")
    # Use eager discovery and ephemeral lifecycle so skills load cleanly on turn 1.
    return SkillToolset(
        skills=[catalog[n] for n in names],
        additional_tools=list(additional_tools),
        discovery_mode=SkillDiscoveryMode.EAGER,
        lifecycle_config=SkillLifecycleConfig(default_mode=SkillLifecycleMode.EPHEMERAL),
    )


# Bridge ADK LlmAgent requests onto injected or production StudioJsonTransport backends.
class StudioTransportAdkLlm(GemmaFunctionCallingMixin, BaseLlm):
    """ADK `BaseLlm` forwarding requests to `StudioJsonTransport` with 1-shot JSON wrapping."""

    transport: StudioJsonTransport
    endpoint: ModelEndpointSpec
    on_usage: Callable[[RawLlmResponse], None]
    _last_raw_json: str = PrivateAttr(default="")

    @property
    def capabilities(self) -> LlmCapabilities:
        """Force `SetModelResponseTool` registration consistently across Gemini and Ollama."""
        return LlmCapabilities(output_schema_and_tools=False)

    @property
    def last_raw_json(self) -> str:
        """Return the latest raw response JSON text emitted by the transport."""
        return self._last_raw_json

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        """Translate an ADK `LlmRequest` to `StudioJsonTransport.generate` and parse tools.

        Args:
            llm_request: Outgoing ADK request carrying instructions, contents, and tools.
            stream: Unused streaming flag kept for `BaseLlm` signature compatibility.

        Yields:
            Normalized `LlmResponse` carrying a `FunctionCall` part and token usage metadata.
        """
        del stream
        # Fold tool declarations and tool call/response parts into Gemma-compatible prompt text.
        self._move_function_calls_into_system_instruction(llm_request)
        texts: list[str] = []
        image_bytes: bytes | None = None
        for content in llm_request.contents:
            for part in content.parts or []:
                if part.text is not None:
                    texts.append(part.text)
                elif part.inline_data and part.inline_data.data:
                    image_bytes = part.inline_data.data
        user_prompt = texts[0] if len(text_parts := texts) == 1 else "\n".join(text_parts)
        raw = await self.transport.generate(
            endpoint=self.endpoint,
            system_instruction=str(llm_request.config.system_instruction or ""),
            user_prompt=user_prompt,
            image_png_bytes=image_bytes,
        )
        self._last_raw_json = raw.json_text
        self.on_usage(raw)
        call_text = raw.json_text
        # Keep explicit ADK tool calls intact; wrap direct schema JSON for SetModelResponseTool.
        try:
            parsed = json.loads(raw.json_text)
        except ValueError:
            parsed = None
        if not (isinstance(parsed, dict) and ("name" in parsed or "function" in parsed)):
            params = parsed if isinstance(parsed, dict) else {"__invalid_json__": raw.json_text}
            call_text = json.dumps({"name": "set_model_response", "parameters": params})
        resp = LlmResponse(
            content=genai_types.Content(
                role="model", parts=[genai_types.Part.from_text(text=call_text)]
            ),
            usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
                prompt_token_count=raw.input_tokens, candidates_token_count=raw.output_tokens
            ),
        )
        self._extract_function_calls_from_response(resp)
        yield resp


# Explicit alphabetically sorted exports required by Ruff RUF022.
__all__ = [
    "StudioTransportAdkLlm",
    "build_live_kit_signatures_md",
    "build_role_skill_toolset",
    "load_studio_skills",
]
