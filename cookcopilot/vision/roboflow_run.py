"""Roboflow perception execution scaffolding."""


def model_requires_api_key(model_id: str) -> bool:
    """Return True for model IDs that are likely hosted/private references."""
    # Alias models (for example rfdetr-base or yolov8n-640) are typically
    # usable without credentials, while hosted references usually contain "/".
    return "/" in model_id


def load_roboflow_model(model_id: str, api_key: str | None):
    """Load a model while enforcing API key only when needed."""
    # Import lazily so module import does not fail in environments where
    # dynamic linker variables need bootstrap first (handled by smoke entrypoint).
    from inference import get_model

    if api_key:
        return get_model(model_id=model_id, api_key=api_key)
    if model_requires_api_key(model_id):
        raise ValueError(
            "ROBOFLOW_API_KEY is required for hosted/private model IDs. "
            "Use an alias model for unauthenticated smoke runs."
        )
    return get_model(model_id)
