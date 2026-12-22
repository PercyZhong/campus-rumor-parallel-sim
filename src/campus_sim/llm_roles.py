"""Isolated, budgeted LLM roles with reproducible request records."""

import hashlib
import json
import re
from pathlib import Path

from .models import ModelClient, ModelRequestError, _json_object_prefix, local_settings


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def local_role_profile(model=None):
    """Resolve non-secret model identity without constructing or calling a client."""
    settings = local_settings()
    return {"provider": "local", "model": model or settings["model"], "temperature": 0.1,
            "base_url": settings["base_url"].rstrip("/"), "enable_thinking": settings["enable_thinking"]}


def local_role_client(max_calls, *, model=None, request_timeout=45):
    return ModelClient(**local_role_profile(model), max_calls=max_calls, request_timeout=request_timeout)


def safe_failure(error):
    """Expose controlled diagnostic codes, never provider exception prose or credentials."""
    result = {"error_type": type(error).__name__}
    if isinstance(error, ModelRequestError):
        result["error_code"] = error.error_code
        if error.http_status is not None:
            result["http_status"] = error.http_status
        if error.error_parameter is not None:
            result["error_parameter"] = error.error_parameter
        return result
    http = re.fullmatch(r"model API returned HTTP (\d{3})", str(error))
    if http:
        result.update(error_code="model_http_error", http_status=int(http[1]))
    elif str(error).startswith("model call limit reached"):
        result["error_code"] = "model_call_limit"
    elif str(error).startswith("model API connection failed"):
        result["error_code"] = "model_connection_failed"
    elif str(error) == "model API TLS handshake timed out":
        result["error_code"] = "model_handshake_timeout"
    elif str(error) == "role response must contain text":
        result["error_code"] = "model_response_not_text"
    elif str(error) == "model response contains no JSON object":
        result["error_code"] = "model_response_not_json"
    elif str(error) == "invalid rating collection":
        result["error_code"] = "invalid_rating_collection"
    elif str(error) == "model API response has no text":
        result["error_code"] = "invalid_model_response"
    else:
        result["error_code"] = "unclassified_role_failure"
    return result


class RoleSession:
    """One role and quota; callers validate outputs before committing any effect."""

    def __init__(self, role, version, client):
        self.role, self.version, self.client = role, version, client
        self.records = []

    @property
    def metadata(self):
        client = self.client
        return {"role": self.role, "prompt_version": self.version,
                "provider": client.provider, "model": client.model,
                "base_url": client.base_url, "temperature": client.temperature,
                "enable_thinking": client.enable_thinking,
                "request_timeout": getattr(client, "request_timeout", 45),
                "max_calls": client.max_calls, "calls": client.calls}

    def request(self, system, packet, *, max_tokens=2000, on_response=None):
        identity = {key: value for key, value in self.metadata.items() if key != "calls"}
        record = {"identity": identity, "input": packet, "system": system,
                  "requested_max_tokens": max_tokens}
        record["request_id"] = digest(record)
        stage = "request"
        try:
            content, usage = self.client._request(
                system, json.dumps(packet, ensure_ascii=False), max_tokens)
            record.update(response=content, usage=usage, status="received")
            if on_response is not None:
                on_response(record)
            stage = "parse"
            if not isinstance(content, str):
                raise TypeError("role response must contain text")
            result = _json_object_prefix(content)
            if not isinstance(result, dict):
                raise TypeError("role response must be a JSON object")
            record["status"] = "received"
        except (ValueError, TypeError, RuntimeError, OSError) as error:
            # Exception messages can contain request URLs or credentials.
            record.update(status="failed", failure_stage=stage, **safe_failure(error))
            self.records.append(record)
            raise
        self.records.append(record)
        return result, record
