"""Mistral reasoning-model (Ministral-3 *-Reasoning-2512) settings for the APPS runner.

Mirrors what ``scripts/run_pless_variants_ministral_3b_lcb_cuda.py`` does for LiveCodeBench (see that
module's docstring for the three smoke-test findings). Kept import-light (no torch / vllm) so
``bench.apps.runner`` stays importable without vLLM.

``MINISTRAL_SYSTEM_PROMPT`` is a verbatim copy of the LCB runner's constant (that file is not imported
because importing it calls ``bench.pless_variants_vllm.register()`` / ``bench.topnsigma_vllm.register()``
and it is sha256-pinned by running launchers). Equality is asserted by
``tests/test_apps_runner_ministral.py::test_system_prompt_identical_to_lcb_runner_constant``.
"""

from __future__ import annotations

# Same substring convention as bench/eval/think_markers.py ("ministral" -> "[/THINK]").
MINISTRAL_MODEL_SUBSTR = "ministral"
MINISTRAL_THINK_END_MARKER = "[/THINK]"

_MINISTRAL_REASONING_INSTRUCTIONS = (
    "# HOW YOU SHOULD THINK AND ANSWER\n\n"
    "First draft your thinking process (inner monologue) until you arrive at "
    "a response. Format your response using Markdown, and use LaTeX for any "
    "mathematical equations. Write both your thoughts and the response in "
    "the same language as the input.\n\n"
    "Your thinking process must follow the template below:[THINK]Your "
    "thoughts or/and draft, like working through an exercise on scratch "
    "paper. Be as casual and as long as you want until you are confident to "
    "generate the response to the user.[/THINK]Here, provide a "
    "self-contained response."
)
MINISTRAL_SYSTEM_PROMPT = (
    _MINISTRAL_REASONING_INSTRUCTIONS + "\n\n"
    "You are an expert Python programmer. You will be given a question "
    "(problem specification) and will generate a correct Python program "
    "that matches the specification and passes all tests."
)

# Text-only engine: skips the vision encoder's memory (measured-working 8B load on a 24 GB 4090).
TEXT_ONLY_LIMIT_MM_PER_PROMPT = {"image": 0}


def is_ministral_model(model_id: str) -> bool:
    """True for Ministral model ids (case-insensitive substring 'ministral')."""
    return MINISTRAL_MODEL_SUBSTR in model_id.lower()


# Block markers that must appear exactly once in a rendered single-turn reasoning prompt. '[THINK]' /
# '[/THINK]' come from the system prompt text; they must be the SPECIAL tokens there (as Mistral's
# reference loader does by splitting the system prompt into text/thinking/text content blocks), not text.
_REQUIRED_SINGLE_MARKERS = ("[THINK]", "[/THINK]", "[SYSTEM_PROMPT]", "[INST]", "[/INST]")


class MinistralPromptMarkerError(RuntimeError):
    """Rendered Ministral prompt lacks the expected special-token markers (fail loud; never swallowed)."""


def check_ministral_prompt_ids(ids: list[int], tokenizer) -> None:
    """Raise MinistralPromptMarkerError unless ``ids`` contain exactly one special id for each of
    '[THINK]', '[/THINK]', '[SYSTEM_PROMPT]', '[INST]', '[/INST]'.

    Ids are resolved with ``tokenizer.convert_tokens_to_ids``; a marker resolving to None or the unk id
    is an error. Motivation: vLLM's MistralTokenizer (engine.get_tokenizer() for Ministral-3 on vLLM
    0.32.0) rendered the '[THINK]'/'[/THINK]' inside the system prompt as plain-text pieces, and only
    2/15 pilot samples per arm then contained [THINK].
    """
    cls = type(tokenizer).__name__
    unk = getattr(tokenizer, "unk_token_id", None)
    problems = []
    for marker in _REQUIRED_SINGLE_MARKERS:
        mid = tokenizer.convert_tokens_to_ids(marker)
        if not isinstance(mid, int) or mid == unk:
            problems.append(f"{marker!r} does not resolve to a special id (got {mid!r})")
            continue
        n = sum(1 for i in ids if i == mid)
        if n != 1:
            problems.append(f"{marker!r} (id {mid}) occurs {n}x, expected exactly 1")
    if problems:
        raise MinistralPromptMarkerError(
            f"Ministral prompt check failed for tokenizer {cls}: the tokenizer renders the reasoning "
            f"markers as plain text or the chat blocks are malformed ({'; '.join(problems)}). Render the "
            "prompt with transformers.AutoTokenizer for the model, not vLLM's engine tokenizer: load with "
            "AutoTokenizer.from_pretrained(model, fix_mistral_regex=True)."
        )


def load_prompt_tokenizer(model_id: str, **extra):
    """HF AutoTokenizer used ONLY to render Ministral prompts (independent of the vLLM engine tokenizer).

    Loads with ``fix_mistral_regex=True``. Measured on GPU2 (transformers 5.19.0): the default load
    returns MistralCommonBackend, which renders the system prompt's [THINK]/[/THINK] as plain text;
    ``fix_mistral_regex=True`` returns TokenizersBackend with ids identical to the local transformers
    5.3.0 reference. transformers 5.3.0 itself rejects the kwarg with a duplicate-kwarg TypeError inside
    ``_patch_mistral_regex``; only that exact error falls back to the default load (with a WARNING;
    ``check_ministral_prompt_ids`` still validates every prompt). Any other rejection raises.
    Honours HF_HUB_OFFLINE (loads from the local cache when set). ``extra`` is forwarded (tests).
    """
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(model_id, fix_mistral_regex=True, **extra)
    except Exception as exc:  # 5.3.0 wraps the TypeError (it retries another loader, which then fails)
        chain, e = [], exc
        while e is not None and len(chain) < 10:
            chain.append(e)
            e = e.__cause__ or e.__context__
        msg = " | ".join(f"{type(x).__name__}: {x}" for x in chain)
        if any(isinstance(x, TypeError) and "got multiple values for keyword argument 'fix_mistral_regex'"
               in str(x) for x in chain):
            print(f"[ministral] WARNING: this transformers version rejects fix_mistral_regex=True ({msg[:300]}); "
                  "loading the prompt tokenizer with defaults (known transformers 5.3.0 behaviour). "
                  "Prompt markers are still validated by check_ministral_prompt_ids.")
            return AutoTokenizer.from_pretrained(model_id, **extra)
        if any(isinstance(x, TypeError) and "fix_mistral_regex" in str(x) for x in chain):
            raise RuntimeError(
                f"AutoTokenizer.from_pretrained({model_id!r}, fix_mistral_regex=True) was rejected by this "
                f"transformers version: {msg}") from exc
        raise
