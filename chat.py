import argparse
import sys

from ollama_client import DEFAULT_MODEL, OllamaError, ask, get_ollama_config


def main() -> None:
    _, default_model = get_ollama_config()

    parser = argparse.ArgumentParser(description="本地 Ollama 问答小助手（低内存优化）")
    parser.add_argument("question", help="要问模型的问题")
    parser.add_argument(
        "--model",
        default=default_model,
        help=f"Ollama 模型名称（默认：{DEFAULT_MODEL}，低内存推荐）",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="限制回复长度，越小越省内存（默认 256）",
    )
    args = parser.parse_args()

    try:
        reply = ask(args.question, model=args.model, num_predict=args.max_tokens)
    except OllamaError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc

    print(reply)


if __name__ == "__main__":
    main()
