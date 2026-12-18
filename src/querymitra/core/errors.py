"""Consistent exception hierarchy. Catch QueryMitraError at boundaries,
specific subclasses inside; never swallow silently."""
class QueryMitraError(Exception):
    """Base for all expected QueryMitra failures."""
    code = "querymitra_error"
class ConfigError(QueryMitraError): code = "config_error"
class AdapterError(QueryMitraError): code = "adapter_error"
class GuardrailError(QueryMitraError): code = "guardrail_error"
class GenerationError(QueryMitraError): code = "generation_error"
class ExecutionError(QueryMitraError): code = "execution_error"
class NotFoundError(QueryMitraError): code = "not_found"
