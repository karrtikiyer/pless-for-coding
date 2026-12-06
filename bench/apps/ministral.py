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
