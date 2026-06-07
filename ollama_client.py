import os
from pathlib import Path

import requests

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:0.5b"
DEFAULT_SYSTEM_PROMPT = "你是 Python 助教，用简洁清晰的中文回答学员的编程问题。"
MAX_QUESTION_LEN = 500
DEFAULT_NUM_CTX = 512
DEFAULT_NUM_PREDICT = 256
DEFAULT_TIMEOUT = 60
MAX_HISTORY_MESSAGES = 6


class OllamaError(Exception):
    pass


def load_env(env_path: Path | None = None) -> dict[str, str]:
    if env_path is None:
        env_path = Path(__file__).resolve().parent / ".env"

    env: dict[str, str] = {}
    if not env_path.exists():
        return env

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip()
    return env


def _env_int(env: dict[str, str], key: str, default: int) -> int:
    raw = env.get(key) or os.getenv(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def get_ollama_config(env: dict[str, str] | None = None) -> tuple[str, str]:
    env = env or load_env()
    base_url = (
        env.get("OLLAMA_HOST")
        or os.getenv("OLLAMA_HOST")
        or DEFAULT_OLLAMA_HOST
    ).rstrip("/")
    model = env.get("OLLAMA_MODEL") or os.getenv("OLLAMA_MODEL") or DEFAULT_MODEL
    return base_url, model


def get_default_system_prompt(env: dict[str, str] | None = None) -> str:
    env = env or load_env()
    return (
        env.get("OLLAMA_SYSTEM_PROMPT")
        or os.getenv("OLLAMA_SYSTEM_PROMPT")
        or DEFAULT_SYSTEM_PROMPT
    )


def check_ollama_status(base_url: str | None = None, timeout: int = 3) -> tuple[bool, str]:
    env = load_env()
    default_base, _ = get_ollama_config(env)
    base_url = (base_url or default_base).rstrip("/")

    try:
        response = requests.get(f"{base_url}/api/tags", timeout=timeout)
        response.raise_for_status()
        return True, "Ollama 已连接，可以开始提问。"
    except requests.exceptions.ConnectionError:
        return False, (
            "Ollama 未启动。请先打开 Ollama 应用，"
            "或在终端执行：ollama serve"
        )
    except requests.exceptions.Timeout:
        return False, "连接 Ollama 超时，请确认本机 Ollama 是否正常运行。"
    except requests.exceptions.RequestException as exc:
        return False, f"无法连接 Ollama：{exc}"


def _build_options(env: dict[str, str], num_predict: int | None = None) -> dict[str, int]:
    options = {
        "num_ctx": _env_int(env, "OLLAMA_NUM_CTX", DEFAULT_NUM_CTX),
        "num_predict": _env_int(env, "OLLAMA_NUM_PREDICT", DEFAULT_NUM_PREDICT),
        "num_batch": 64,
    }
    if num_predict is not None:
        options["num_predict"] = num_predict
    return options


def _trim_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    trimmed: list[dict[str, str]] = []
    for message in messages:
        role = message.get("role", "")
        content = message.get("content", "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        if role == "user" and len(content) > MAX_QUESTION_LEN:
            content = content[:MAX_QUESTION_LEN]
        trimmed.append({"role": role, "content": content})
    if len(trimmed) > MAX_HISTORY_MESSAGES:
        trimmed = trimmed[-MAX_HISTORY_MESSAGES:]
    return trimmed


def _build_api_messages(
    messages: list[dict[str, str]],
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    api_messages: list[dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        api_messages.append({"role": "system", "content": system_prompt.strip()})
    api_messages.extend(_trim_messages(messages))
    return api_messages


def ask_messages(
    messages: list[dict[str, str]],
    model: str | None = None,
    base_url: str | None = None,
    *,
    system_prompt: str | None = None,
    num_predict: int | None = None,
    timeout: int | None = None,
) -> str:
    env = load_env()
    default_base, default_model = get_ollama_config(env)
    base_url = (base_url or default_base).rstrip("/")
    model = model or default_model
    api_messages = _build_api_messages(messages, system_prompt)

    if not api_messages or api_messages[-1]["role"] != "user":
        raise OllamaError("问题不能为空。")

    options = _build_options(env, num_predict)
    url = f"{base_url}/api/chat"
    request_timeout = timeout or _env_int(env, "OLLAMA_TIMEOUT", DEFAULT_TIMEOUT)

    try:
        response = requests.post(
            url,
            json={
                "model": model,
                "messages": api_messages,
                "stream": False,
                "keep_alive": 0,
                "options": options,
            },
            timeout=request_timeout,
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise OllamaError(
            "无法连接 Ollama。请先启动 Ollama 应用，或在终端运行：ollama serve"
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise OllamaError(
            f"请求超时（{request_timeout} 秒）。"
            "模型可能正在首次加载，请稍后重试；"
            "或换更小模型，例如：ollama pull qwen2.5:0.5b"
        ) from exc
    except requests.exceptions.HTTPError as exc:
        if response.status_code == 404:
            raise OllamaError(
                f"模型 '{model}' 未找到。请先执行：ollama pull {model}"
            ) from exc
        raise OllamaError(
            f"Ollama 返回错误（{response.status_code}）：{response.text}"
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise OllamaError(f"调用失败：{exc}") from exc

    return response.json()["message"]["content"]


def ask(
    question: str,
    model: str | None = None,
    base_url: str | None = None,
    *,
    system_prompt: str | None = None,
    num_predict: int | None = None,
) -> str:
    question = question.strip()
    if not question:
        raise OllamaError("问题不能为空。")
    return ask_messages(
        [{"role": "user", "content": question}],
        model=model,
        base_url=base_url,
        system_prompt=system_prompt,
        num_predict=num_predict,
    )
