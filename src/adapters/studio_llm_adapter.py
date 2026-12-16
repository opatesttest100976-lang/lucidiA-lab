"""Concrete Studio LLM & Vision Critic adapter (`src.adapters.studio_llm_adapter`).

Implements `ScriptSynthesisPort`, `SceneCoderPort`, and Zero-History
`VisionCriticPort` behind `src/ports/studio_port.py`, enforcing IPI fencing,
fail-closed `X1000X` placeholder restoration, strict `extra="forbid"` JSON
validation, `5 MB` PNG verification, and `StoragePort` budget ledger logging.
"""

from __future__ import annotations

import stat
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.adapters.gemini_triage_adapter import RawLlmResponse
from src.adapters.studio_json_transport import DefaultStudioJsonTransport, StudioJsonTransport
from src.adapters.subagent_harness import (
    activate_toolset_skill,
    compose_blueprint_prompts,
    compose_scene_coder_prompts,
    compose_translator_prompts,
    compose_vision_critic_prompts,
    diagnose_localization_failure,
    run_skilled_subagent,
)
from src.curation.content_models import BudgetUsageEntry
from src.curation.content_normalizer import normalize_unicode_nfc
from src.curation.exceptions import SchemaValidationError
from src.curation.locale_policy import LocaleFontProfile, resolve_locale_font_profile
from src.curation.synthesis_brief import SynthesisBrief
from src.ports.storage_port import StoragePort
from src.studio import models as sm
from src.studio.exceptions import PixelQaError, StaticGuardError, StudioError
from src.studio.locale_pack import (
    LocalizedScriptPack,
    PhoneticEntry,
    restore_preserved_terms,
)
from src.studio.model_routing import ModelEndpointSpec, NodeRole
from src.studio.scene_linter import lint_scene_candidate

# Shared strict Pydantic v2 config preventing unexpected keys or NaN/Inf floats.
_STRICT_CONFIG = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
_MAX_CONTACT_SHEET_BYTES = 5 * 1024 * 1024
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_FLASH_IN_USD_M, _FLASH_OUT_USD_M = 0.30, 2.50


# Strict internal Pydantic models validating untrusted JSON from Studio LLM RPCs.
class _BlueprintPayload(BaseModel):
    """Strict schema for blueprint architect JSON responses."""

    model_config = _STRICT_CONFIG
    scene_id: str = Field(min_length=1)
    beats: tuple[sm.SceneBeatSpec, ...] = Field(min_length=1)
    target_duration_seconds: float = Field(gt=0.0)


class _LocalizedTranslationPayload(BaseModel):
    """Strict schema for localized script translator JSON responses."""

    model_config = _STRICT_CONFIG
    strings: dict[str, str]
    narration_beats: dict[str, str]
    phonetic_glossary: tuple[PhoneticEntry, ...] = ()
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    hashtags: tuple[str, ...] = ()


class _SceneCodePayload(BaseModel):
    """Strict schema for scene coder JSON responses."""

    model_config = _STRICT_CONFIG
    source_code: str = Field(min_length=1)


# Compute USD spend while keeping local endpoints strictly at 0.0 USD.
def _compute_studio_usd(in_tokens: int, out_tokens: int, *, zero_cost_local: bool) -> float:
    """Compute estimated USD cost for a Studio LLM or Vision RPC.

    Args:
        in_tokens: Reported prompt token count.
        out_tokens: Reported completion token count.
        zero_cost_local: Whether the endpoint runs locally at zero API cost.

    Returns:
        `0.0` for local endpoints, otherwise positive micro-dollar cost estimate.
    """
    if zero_cost_local:
        return 0.0
    usd = round((in_tokens * _FLASH_IN_USD_M + out_tokens * _FLASH_OUT_USD_M) / 1_000_000.0, 6)
    return usd if usd > 0.0 else 0.0001


# Enforce regular-file, PNG magic-header, and 5 MB payload cap before Vision RPC.
def _read_validated_png(contact_sheet_path: str) -> bytes:
    """Read and validate a local PNG contact sheet within the 5 MB payload cap.

    Args:
        contact_sheet_path: Filesystem path to the rendered 2x2 contact sheet PNG.

    Returns:
        Raw PNG file bytes.

    Raises:
        PixelQaError: If the path is blank, not a regular file, empty, `> 5 MB`,
            or lacks a valid PNG file signature.
    """
    cleaned = contact_sheet_path.strip()
    if not cleaned:
        raise PixelQaError("contact_sheet_path must not be blank.")
    path = Path(cleaned)
    try:
        st = path.stat()
        if not stat.S_ISREG(st.st_mode):
            raise PixelQaError(f"Contact sheet is not a regular file: {path}")
        if st.st_size <= 0 or st.st_size > _MAX_CONTACT_SHEET_BYTES:
            raise PixelQaError(f"Contact sheet size {st.st_size} exceeds (0, 5 MB].")
        raw = path.read_bytes()
    except OSError as err:
        raise PixelQaError(f"Failed to read contact sheet {path}: {err}") from err
    # Re-verify byte length and PNG header to guard against TOCTOU file swaps.
    if len(raw) > _MAX_CONTACT_SHEET_BYTES or not raw.startswith(_PNG_SIGNATURE):
        raise PixelQaError(f"Contact sheet {path} is not a valid PNG <= 5 MB.")
    return raw


# Hexagonal adapter implementing ScriptSynthesisPort, SceneCoderPort, and VisionCriticPort.
class StudioLlmAdapter:
    """Adapter implementing `ScriptSynthesisPort`, `SceneCoderPort`, and `VisionCriticPort`."""

    def __init__(
        self,
        *,
        transport: StudioJsonTransport | None = None,
        storage: StoragePort | None = None,
        billing_month_fn: Callable[[], str] | None = None,
        api_key: str | None = None,
        ollama_http_transport: httpx.AsyncBaseTransport | None = None,
        max_schema_attempts: int = 2,
        max_coder_lint_attempts: int = 2,
    ) -> None:
        """Initialize the concrete Studio LLM and Vision adapter.

        Args:
            transport: Optional `StudioJsonTransport` override for hermetic testing.
            storage: Optional `StoragePort` receiving `BudgetUsageEntry` ledger rows.
            billing_month_fn: Optional callable returning `YYYY-MM` billing period.
            api_key: Optional explicit Gemini API key passed to default transport.
            ollama_http_transport: Optional `httpx.AsyncBaseTransport` for Ollama tests.
            max_schema_attempts: Bounded attempts (`>= 1`) for schema/token validation.
            max_coder_lint_attempts: Bounded pre-Manim SceneCoder verification attempts (`>= 1`).

        Raises:
            StudioError: If attempt bounds are booleans or `< 1`.
        """
        # Reject booleans and non-positive attempt counts fail-closed at construction.
        if (
            isinstance(max_schema_attempts, bool)
            or max_schema_attempts < 1
            or isinstance(max_coder_lint_attempts, bool)
            or max_coder_lint_attempts < 1
        ):
            raise StudioError("max_schema_attempts and max_coder_lint_attempts must be >= 1.")
        # Default to dynamic Gemini/Ollama transport when no test seam is injected.
        self._transport: StudioJsonTransport = transport or DefaultStudioJsonTransport(
            api_key=api_key, ollama_http_transport=ollama_http_transport
        )
        self._storage = storage
        self._billing_month_fn = billing_month_fn or (lambda: datetime.now(UTC).strftime("%Y-%m"))
        self._max_schema_attempts = max_schema_attempts
        self._max_coder_lint_attempts = max_coder_lint_attempts

    def _record_usage(self, ep: ModelEndpointSpec, operation: str, raw: RawLlmResponse) -> None:
        """Persist token and USD usage to `StoragePort` when configured.

        Args:
            ep: `ModelEndpointSpec` used for the completed RPC.
            operation: Ledger operation label.
            raw: `RawLlmResponse` carrying token counters.
        """
        if self._storage is None:
            return
        # Stamp UTC ledger entries so MonthlyBudgetGuard tracks cumulative Studio spend.
        now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        usd = _compute_studio_usd(
            raw.input_tokens, raw.output_tokens, zero_cost_local=ep.zero_cost_local
        )
        self._storage.record_budget_usage(
            BudgetUsageEntry(
                entry_id=f"studio-{uuid.uuid4().hex}",
                billing_month=self._billing_month_fn(),
                provider=ep.provider,
                operation=operation,
                estimated_usd=usd,
                recorded_at=now_iso,
                input_tokens=raw.input_tokens,
                output_tokens=raw.output_tokens,
            )
        )

    async def synthesize_blueprint(
        self,
        brief: SynthesisBrief,
        visual_style: sm.VisualStyle,
        aspect_profile: sm.AspectProfile,
        endpoint: ModelEndpointSpec,
    ) -> sm.SceneBlueprint:
        """Synthesize a language-neutral `SceneBlueprint` from fenced brief markdown.

        Args:
            brief: Immutable `SynthesisBrief` v1 handoff from Context A.
            visual_style: Target clean-room visual engine.
            aspect_profile: Target aspect ratio profile (`16:9` or `9:16`).
            endpoint: Resolved `ModelEndpointSpec` for `BLUEPRINT_ARCHITECT`.

        Returns:
            Strictly validated immutable `SceneBlueprint`.

        Raises:
            SchemaValidationError: If the LLM emits invalid or extra JSON fields.
            StudioError: If the underlying transport fails.
        """
        # Run ephemeral ADK BlueprintArchitect sub-agent with native SkillToolset & bounded retry.
        sys_inst, prompt = compose_blueprint_prompts(brief, visual_style, aspect_profile)
        payload = await run_skilled_subagent(
            agent_name="blueprint_architect",
            role=NodeRole.BLUEPRINT_ARCHITECT,
            endpoint=endpoint,
            transport=self._transport,
            on_usage=lambda raw: self._record_usage(endpoint, "blueprint_synthesis", raw),
            system_instruction=sys_inst,
            user_prompt=prompt,
            output_schema=_BlueprintPayload,
            max_submissions=self._max_schema_attempts,
        )
        return sm.SceneBlueprint(
            brief_id=brief.brief_id,
            scene_id=payload.scene_id,
            visual_style=visual_style,
            aspect_profile=aspect_profile,
            beats=payload.beats,
            target_duration_seconds=float(payload.target_duration_seconds),
        )

    async def localize_script(
        self,
        brief: SynthesisBrief,
        blueprint: sm.SceneBlueprint,
        font_profile: LocaleFontProfile,
        endpoint: ModelEndpointSpec,
    ) -> LocalizedScriptPack:
        """Localize storyboard strings and narration beats with fail-closed `X1000X` masking.

        Args:
            brief: Source `SynthesisBrief` carrying preserved terms and attributions.
            blueprint: Storyboard blueprint defining beat and string keys.
            font_profile: Target `LocaleFontProfile`.
            endpoint: Resolved `ModelEndpointSpec` for `LOCALE_TRANSLATOR`.

        Returns:
            Validated `LocalizedScriptPack` aligned with `font_profile`.

        Raises:
            SchemaValidationError: If JSON fails `extra="forbid"` or `X1000X` tokens drift.
            StudioError: If the underlying transport fails.
        """
        # Resolve canonical font profile and build grounded user prompt + X1000X token map.
        fp = resolve_locale_font_profile(font_profile.locale)
        sys_inst, prompt, token_map, tokens_json = compose_translator_prompts(brief, blueprint, fp)
        expected_keys = [k for b in blueprint.beats for k in b.string_keys]
        expected_beats = [b.beat_id for b in blueprint.beats]

        # Restore preserved technical terms inside a single NFC-normalized field.
        def _restore_field(text: str) -> str:
            """Restore placeholders present in `text` while rejecting stray tokens."""
            sub_map = {tok: term for tok, term in token_map.items() if tok in text}
            return normalize_unicode_nfc(restore_preserved_terms(text, sub_map))

        # Format deterministic translator feedback listing omitted keys, beats, and tokens.
        def _loc_feedback(err: Exception, raw_json: str) -> str:
            """Format bounded retry feedback naming missing keys, beats, and X1000X tokens."""
            diag = diagnose_localization_failure(
                raw_json,
                err,
                expected_keys=expected_keys,
                expected_beats=expected_beats,
                token_map=token_map,
            )
            return (
                f"RETRY: Previous JSON failed validation ({diag}).\n"
                f"previous_json={raw_json[:4000]}\n"
                "Edit previous_json minimally to fix all errors and include every token in "
                f"tokens={tokens_json} verbatim inside `narration_beats` or `strings`."
            )

        # Verify every expected X1000X token survived translation verbatim before accepting.
        async def _check_tokens(
            payload: _LocalizedTranslationPayload, raw_json: str, _ctx: Any, _ts: Any
        ) -> str | None:
            """Verify all expected X1000X placeholders survived translation verbatim."""
            vals = [payload.title, payload.description, *payload.hashtags]
            joined = "\n".join(
                [*vals, *payload.strings.values(), *payload.narration_beats.values()]
            )
            try:
                restore_preserved_terms(joined, token_map)
            except SchemaValidationError as err:
                return _loc_feedback(err, raw_json)
            return None

        # Route Pydantic schema validation errors through the same localization diagnostics.
        def _on_val_err(err: ValidationError, raw_json: str) -> str:
            """Translate Pydantic schema failures into bounded translator retry guidance."""
            return _loc_feedback(err, raw_json)

        # Delegate localization to ADK LocaleTranslator sub-agent with SkillToolset enabled.
        payload = await run_skilled_subagent(
            agent_name="locale_translator",
            role=NodeRole.LOCALE_TRANSLATOR,
            endpoint=endpoint,
            transport=self._transport,
            on_usage=lambda raw: self._record_usage(endpoint, "locale_localization", raw),
            system_instruction=sys_inst,
            user_prompt=prompt,
            output_schema=_LocalizedTranslationPayload,
            max_submissions=self._max_schema_attempts,
            post_validate=_check_tokens,
            on_validation_error=_on_val_err,
        )
        # Bind canonical font profile typography and mandatory CC-BY-4.0 attribution footer.
        return LocalizedScriptPack(
            brief_id=brief.brief_id,
            locale=fp.locale,
            script_direction=fp.direction,
            font_family=fp.font_family,
            code_font_family=fp.code_font_family,
            visual_qa_supported=fp.visual_qa_supported,
            strings={k: _restore_field(v) for k, v in payload.strings.items()},
            narration_beats={k: _restore_field(v) for k, v in payload.narration_beats.items()},
            phonetic_glossary=payload.phonetic_glossary,
            title=_restore_field(payload.title),
            description=_restore_field(payload.description),
            hashtags=tuple(_restore_field(tag) for tag in payload.hashtags),
            cc_by_attribution_footer=" | ".join(brief.cc_by_attribution_lines),
        )

    async def generate_scene_code(
        self,
        blueprint: sm.SceneBlueprint,
        script_pack: LocalizedScriptPack,
        alignment: sm.AlignmentTrack,
        endpoint: ModelEndpointSpec,
        *,
        prior_source: str | None = None,
        repair_feedback: Sequence[str] = (),
    ) -> str:
        """Synthesize or repair clean-room Manim Python scene code synchronized to audio.

        Args:
            blueprint: Storyboard blueprint defining beats and visual intent.
            script_pack: Externalized localized strings and typography profile.
            alignment: Monotonic `AlignmentTrack` for `BeatClock` timing cues.
            endpoint: Resolved `ModelEndpointSpec` (initial or escalated).
            prior_source: Optional previous scene source on retry attempts.
            repair_feedback: Optional static-guard, Gate A, or Gate B feedback lines.

        Returns:
            Raw scene Python source string for downstream `validate_scene_source`.

        Raises:
            SchemaValidationError: If the response violates `{"source_code": str}`.
            StudioError: If the underlying transport fails.
        """
        # Run SceneCoder ADK LlmAgent with progressive skills, lint tool, and pre-Manim guard.
        sys_inst, prompt = compose_scene_coder_prompts(
            blueprint,
            script_pack,
            alignment,
            prior_source=prior_source,
            repair_feedback=repair_feedback,
        )
        allowed_keys = tuple(script_pack.strings.keys())
        coder_role = (
            NodeRole.SCENE_CODER_ESCALATION
            if (prior_source or repair_feedback)
            else NodeRole.SCENE_CODER_INITIAL
        )

        # Expose pre-Manim lint tool unlocked by SkillToolset during interactive coding turns.
        def lint_manim_scene(source_code: str) -> dict[str, object]:
            """Run pre-Manim static AST and signature checks on candidate Python scene code.

            Args:
                source_code: Complete candidate Manim Python scene source code.

            Returns:
                Dictionary containing boolean `passed` flag and defect `issues` list.
            """
            rep = lint_scene_candidate(
                source_code, blueprint.visual_style, allowed_string_keys=allowed_keys
            )
            return {"passed": rep.passed, "issues": list(rep.issues)}

        # Reject defective final submissions and activate surgical repair skill + line numbers.
        async def _post_lint(
            payload: _SceneCodePayload, _raw: str, ctx: Any, ts: Any
        ) -> str | None:
            """Verify final scene submission statically and activate repair skill on defects."""
            report = lint_scene_candidate(
                payload.source_code, blueprint.visual_style, allowed_string_keys=allowed_keys
            )
            if report.passed:
                return None
            await activate_toolset_skill(ts, ctx, "manim-surgical-repair")
            numbered = "\n".join(
                f"{i}: {ln}" for i, ln in enumerate(payload.source_code.splitlines(), 1)
            )
            return (
                f"{report.format_feedback(payload.source_code)}\nnumbered_prior_source:\n{numbered}"
            )

        # Run bounded ADK SceneCoder loop with progressive skills and fail-closed lint guard.
        result = await run_skilled_subagent(
            agent_name="scene_coder",
            role=coder_role,
            endpoint=endpoint,
            transport=self._transport,
            on_usage=lambda raw: self._record_usage(endpoint, "scene_code_generation", raw),
            system_instruction=sys_inst,
            user_prompt=prompt,
            output_schema=_SceneCodePayload,
            max_submissions=self._max_coder_lint_attempts,
            post_validate=_post_lint,
            additional_callables=[lint_manim_scene],
            has_code_or_math=any(bool(b.code_snippet or b.math_tex) for b in blueprint.beats),
            has_repair=bool(prior_source or repair_feedback),
            schema_fast_fail=True,
            terminal_error_cls=StaticGuardError,
        )
        return result.source_code

    # Strict 4-argument Zero-History Gate B critic passing ZERO scene code or prior history.
    async def critique_contact_sheet(
        self,
        contact_sheet_path: str,
        blueprint: sm.SceneBlueprint,
        font_profile: LocaleFontProfile,
        endpoint: ModelEndpointSpec,
    ) -> sm.VisualCritiqueVerdict:
        """Audit a 2x2 contact sheet PNG independently of coder source or chat history.

        Args:
            contact_sheet_path: Path to the local 2x2 contact sheet PNG (`<= 5 MB`).
            blueprint: Storyboard blueprint specifying aspect and beat intent.
            font_profile: Expected locale typography and LTR/RTL direction profile.
            endpoint: Cross-family `ModelEndpointSpec` for `VISION_CRITIC_GATE_B`.

        Returns:
            Strictly validated `VisualCritiqueVerdict` (`APPROVE` or `REVISE`).

        Raises:
            PixelQaError: If the contact sheet fails regular-file, PNG, or `5 MB` checks.
            SchemaValidationError: If the critic JSON violates `VisualCritiqueVerdict`.
            StudioError: If the multimodal vision RPC fails.
        """
        # Validate local PNG magic bytes and 5 MB size cap before calling Vision RPC.
        png_bytes = _read_validated_png(contact_sheet_path)
        sys_inst, prompt = compose_vision_critic_prompts(blueprint, font_profile)
        return await run_skilled_subagent(
            agent_name="vision_critic_gate_b",
            role=NodeRole.VISION_CRITIC_GATE_B,
            endpoint=endpoint,
            transport=self._transport,
            on_usage=lambda raw: self._record_usage(endpoint, "vision_critic_gate_b", raw),
            system_instruction=sys_inst,
            user_prompt=prompt,
            output_schema=sm.VisualCritiqueVerdict,
            max_submissions=1,
            image_png_bytes=png_bytes,
            zero_history=True,
            schema_fast_fail=True,
        )


# Explicit alphabetically sorted exports required by Ruff RUF022.
__all__ = ["DefaultStudioJsonTransport", "StudioJsonTransport", "StudioLlmAdapter"]
