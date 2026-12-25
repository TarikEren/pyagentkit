# src/pyagentkit/_helpers.py
# Logic shared by `Agent` and `AsyncAgent`

import inspect
import re
from typing import Any, Callable, Iterable, get_type_hints

from pydantic import ConfigDict, TypeAdapter, ValidationError
from pydantic.errors import PydanticUserError

# The opening fence may carry a language tag. Without a newline after it, only
# `json` is treated as a tag, so that the first word of the content isn't eaten.
_FENCE_OPEN = re.compile(r"\A```(?:[\w+-]*[ \t]*\r?\n|json\b)?\s*")
_FENCE_CLOSE = re.compile(r"\s*```\Z")

_COERCION_CONFIG = ConfigDict(coerce_numbers_to_str=True, arbitrary_types_allowed=True)


def strip_code_fence(text: str) -> str:
    """Removes a Markdown code fence wrapping the entire text, if there is one"""
    text = text.strip()
    if not text.startswith("```"):
        return text
    return _FENCE_CLOSE.sub("", _FENCE_OPEN.sub("", text))


def is_model_available(llm_name: str, available: Iterable[str | None]) -> bool:
    """Checks for a model, treating an untagged name as `:latest` like Ollama does"""
    # Only look at the last segment, a registry host may contain a port
    if ":" not in llm_name.rsplit("/", 1)[-1]:
        llm_name = f"{llm_name}:latest"
    return llm_name in available


def _type_adapter(annotation: Any) -> TypeAdapter | None:
    """Returns None if pydantic can't validate the annotation"""
    try:
        return TypeAdapter(annotation, config=_COERCION_CONFIG)
    except PydanticUserError:
        pass
    # Types with their own config (such as BaseModel) don't accept another one
    try:
        return TypeAdapter(annotation)
    except PydanticUserError:
        return None


def coerce_params(
    function: Callable[..., Any], params: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """
    Converts model-provided arguments to the types the tool declares.

    Parameters without a usable annotation are passed through unchanged.

    Returns:
        The converted arguments and a list of readable errors
    """
    try:
        hints = get_type_hints(function, include_extras=True)
    except Exception:
        # Unresolvable forward reference, use whatever isn't a string
        hints = {
            name: param.annotation
            for name, param in inspect.signature(function).parameters.items()
            if param.annotation is not inspect.Parameter.empty
            and not isinstance(param.annotation, str)
        }

    result = dict(params)
    errors: list[str] = []
    for name, value in params.items():
        if name not in hints:
            continue
        adapter = _type_adapter(hints[name])
        if adapter is None:
            continue
        try:
            result[name] = adapter.validate_python(value)
        except ValidationError as exc:
            for error in exc.errors():
                path = ".".join(map(str, (name, *error["loc"])))
                errors.append(f"Invalid value for parameter `{path}`: {error['msg']}")
    return result, errors
