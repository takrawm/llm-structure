__all__ = ["softmax"]


def __getattr__(name: str):
    if name == "softmax":
        from transformer.softmax import softmax as _softmax

        return _softmax
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
