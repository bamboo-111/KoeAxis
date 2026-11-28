"""LLM call exception hierarchy for official text LLM provider."""
from __future__ import annotations


class LLMError(Exception):
    """Base exception for LLM calls."""

    def __init__(self, message: str, error_code: str = "LLM_ERROR") -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code


class LLMAuthError(LLMError):
    """LLM authentication failure (invalid or expired API key)."""

    def __init__(self, detail: str = "") -> None:
        msg = "LLM 认证失败，请检查 API Key"
        if detail:
            msg += f": {detail}"
        super().__init__(msg, "LLM_AUTH_ERROR")


class LLMRateLimitError(LLMError):
    """LLM rate limit or transient upstream error."""

    def __init__(self, detail: str = "") -> None:
        msg = "LLM 请求频率超限，请稍后重试"
        if detail:
            msg += f": {detail}"
        super().__init__(msg, "LLM_RATE_LIMIT_ERROR")


class LLMConnectionError(LLMError):
    """Connection or HTTP transport failure."""

    def __init__(self, detail: str = "") -> None:
        msg = "无法连接到 LLM 服务，请检查网络和 Base URL"
        if detail:
            msg += f": {detail}"
        super().__init__(msg, "LLM_CONNECTION_ERROR")


class LLMResponseError(LLMError):
    """Invalid or empty LLM response payload."""

    def __init__(self, detail: str = "") -> None:
        msg = "LLM 返回了无效响应"
        if detail:
            msg += f": {detail}"
        super().__init__(msg, "LLM_RESPONSE_ERROR")
