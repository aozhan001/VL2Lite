"""Prompt construction for text knowledge distillation."""

from __future__ import annotations

from collections.abc import Sequence


DEFAULT_PROMPT_TEMPLATES = (
    "a photo of a {class_name}",
    "a photo of the {class_name}",
    "a close-up photo of a {class_name}",
)


def normalize_class_name(class_name: str) -> str:
    """Normalize dataset class directory names for text prompts."""

    return class_name.replace("_", " ").replace("-", " ").strip()


def build_class_prompts(
    class_names: Sequence[str],
    templates: Sequence[str] | None = None,
) -> list[list[str]]:
    """Build one prompt list per class.

    The paper provides the example prompt "A photo of a [class name]". The
    reproduction config allows multiple templates; encoded features are averaged
    per class by the Lightning module.
    """

    prompt_templates = tuple(templates or DEFAULT_PROMPT_TEMPLATES)
    prompts: list[list[str]] = []
    for class_name in class_names:
        clean_name = normalize_class_name(class_name)
        prompts.append([template.format(class_name=clean_name) for template in prompt_templates])
    return prompts
