"""
@author Concordance / Rémy SIAHAAN
"""
import inspect


class NotLoadedError(RuntimeError):
    def __init__(self, name: str | None = None, details: str | None = None):
        if name is None:
            stack = inspect.stack()
            caller_frame = stack[1].frame
            name = "Unknown"
            if "self" in caller_frame.f_locals:
                name = caller_frame.f_locals["self"].__class__.__name__
        msg = f"'{name}' is not loaded."
        if details:
            msg += " " + details
        super().__init__(msg)

    pass


class ImmutableAttributeError(TypeError, AttributeError):
    def __init__(self, attribute_name: str, details: str | None = None):
        msg = f"Attribute '{attribute_name}' is immutable."
        if details:
            msg += " " + details
        super().__init__(msg)

    pass


class ModelCompileAttentionImplementationError(ValueError):
    def __init__(self, details: str | None = None):
        msg = "Invalid model compile/attention implementation combination."
        if details:
            msg += " " + details
        super().__init__(msg)


class TritonNotAvailableError(RuntimeError):
    def __init__(self, details: str | None = None):
        msg = "Triton not available."
        if details:
            msg += " " + details
        super().__init__(msg)


class KernelError(RuntimeError):
    def __init__(self, name: str, details: str | None = None):
        msg = f"Kernel {name} is unknown / unavailable / not supported."
        if details:
            msg += " " + details
        super().__init__(msg)
