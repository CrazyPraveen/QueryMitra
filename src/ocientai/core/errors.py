"""Consistent exception hierarchy. Catch OcientAIError at boundaries,
specific subclasses inside; never swallow silently."""
class OcientAIError(Exception):
    """Base for all expected OcientAI failures."""
    code = "ocientai_error"
class ConfigError(OcientAIError): code = "config_error"
class AdapterError(OcientAIError): code = "adapter_error"
class GuardrailError(OcientAIError): code = "guardrail_error"
class GenerationError(OcientAIError): code = "generation_error"
class ExecutionError(OcientAIError): code = "execution_error"
class NotFoundError(OcientAIError): code = "not_found"

QueryMitraError = OcientAIError  # legacy alias (pre-rename name)
