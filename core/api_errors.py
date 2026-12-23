# Copyright (c) llamaMan. Licensed under the Elastic License 2.0 - see LICENSE.

"""Error bodies on the model API, in each client family's shape (#201).

  ollama     {"error": "<message>"}
  openai     {"error": {"message": "<message>", "code": "<code>"}}
  anthropic  {"type": "error", "error": {"type": "<by status>", "message": "<message>",
                                         "details": {"error_code": "<code>"}}}

The pipeline knows its route's family. Code outside it (auth, the cluster,
the gate) picks the family from the request path with family_for_path.
"""

# Anthropic's error type for each HTTP status it documents. 422 and 503 aren't
# among them; they map to the nearest type.
_ANTHROPIC_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    402: "billing_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    422: "invalid_request_error",
    429: "rate_limit_error",
    500: "api_error",
    503: "overloaded_error",
    504: "timeout_error",
    529: "overloaded_error",
}

ANTHROPIC_PATH = "/v1/messages"


def anthropic_error_type(status: int) -> str:
    kind = _ANTHROPIC_TYPES.get(status)
    if kind:
        return kind
    return "api_error" if status >= 500 else "invalid_request_error"


def family_for_path(path: str) -> str:
    if path.startswith("/api/"):
        return "ollama"
    if path == ANTHROPIC_PATH or path.startswith(ANTHROPIC_PATH + "/"):
        return "anthropic"
    return "openai"


def error_payload(family: str, message: str, status: int, code: str | None = None) -> dict:
    if family == "ollama":
        return {"error": message}
    if family == "anthropic":
        error = {"type": anthropic_error_type(status), "message": message}
        if code:
            error["details"] = {"error_code": code}
        return {"type": "error", "error": error}
    error = {"message": message}
    if code:
        error["code"] = code
    return {"error": error}
