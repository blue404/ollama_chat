import streamlit as st

from ollama_client import (
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    OllamaError,
    ask_messages,
    check_ollama_status,
    get_default_system_prompt,
    get_ollama_config,
)

SYSTEM_PRESETS = {
    "Python 助教": DEFAULT_SYSTEM_PROMPT,
    "通用助手": "你是一个 helpful 的中文助手，回答简洁准确。",
    "代码审查": "你是代码审查助手，重点指出 bug、可读性问题和改进建议。",
    "自定义": "",
}

st.set_page_config(page_title="Ollama 小助手", page_icon="💬", layout="wide")

st.title("本地 Ollama 问答小助手")
st.caption("两栏界面：左侧输入，右侧查看对话历史")

if "messages" not in st.session_state:
    st.session_state.messages = []

_, default_model = get_ollama_config()
default_system_prompt = get_default_system_prompt()
ollama_ok, ollama_status = check_ollama_status()

if ollama_ok:
    st.success(ollama_status)
else:
    st.error(ollama_status)

col_input, col_history = st.columns([1, 1.4], gap="large")

with col_input:
    st.subheader("输入区")

    preset = st.selectbox("系统提示词模板", list(SYSTEM_PRESETS.keys()), index=0)
    if preset == "自定义":
        system_prompt = st.text_area(
            "自定义系统提示词",
            value=default_system_prompt,
            height=100,
            placeholder="例如：你是 Python 助教，用简洁中文回答。",
        )
    else:
        system_prompt = SYSTEM_PRESETS[preset]
        st.text_area("当前系统提示词", value=system_prompt, height=100, disabled=True)

    prompt = st.text_area(
        "你的问题",
        height=140,
        placeholder="例如：list 和 tuple 有什么区别？",
    )

    model = st.text_input("模型名称", value=default_model)
    max_tokens = st.slider("最大回复长度", min_value=64, max_value=512, value=256, step=32)
    timeout = st.slider("请求超时（秒）", min_value=15, max_value=180, value=60, step=15)

    btn_col1, btn_col2 = st.columns(2)
    submit = btn_col1.button("发送", type="primary", use_container_width=True)
    clear = btn_col2.button("清空对话", use_container_width=True)

    if clear:
        st.session_state.messages = []
        st.rerun()

    st.markdown("**低内存推荐**")
    st.code("ollama pull qwen2.5:0.5b", language="bash")

with col_history:
    st.subheader("对话历史")

    if not st.session_state.messages:
        st.info("还没有对话。请在左侧输入问题并点击「发送」。")
    else:
        for message in st.session_state.messages:
            role_label = "你" if message["role"] == "user" else "助手"
            with st.chat_message(message["role"]):
                st.markdown(f"**{role_label}：** {message['content']}")

if submit:
    question = prompt.strip()
    if not question:
        st.warning("请输入问题后再发送。")
    elif not ollama_ok:
        st.error("Ollama 未连接，请先启动 Ollama 后再提问。")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.spinner("思考中，请稍候..."):
            try:
                reply = ask_messages(
                    st.session_state.messages,
                    model=model,
                    system_prompt=system_prompt,
                    num_predict=max_tokens,
                    timeout=timeout,
                )
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply}
                )
            except OllamaError as exc:
                st.session_state.messages.pop()
                st.error(str(exc))
        st.rerun()
