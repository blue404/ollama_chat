# Ollama 本地 AI 小助手

连接本机 [Ollama](https://ollama.com/)，在浏览器或命令行里向本地大模型提问。

## 前置条件

1. 已安装并启动 Ollama（Windows/macOS 打开 Ollama 应用即可）
2. 已拉取模型。**内存 8GB 左右请用小模型**：

```bash
ollama pull qwen2.5:0.5b
```

内存 16GB+ 可改用：`ollama pull qwen3:4b`

3. Python 3.10+

## 安装

```bash
cd ollama_chat
pip install -r requirements.txt
```

## 使用

### 1. 网页版（推荐）

```bash
streamlit run app.py
```

浏览器会自动打开（默认 `http://localhost:8501`）。

**3 小时版功能：**

- 两栏界面：左侧输入区，右侧对话历史
- 系统提示词：内置「Python 助教」等模板，也可自定义
- 启动时检测 Ollama 是否在线，未启动时显示中文提示
- 支持设置请求超时，超时后给出友好报错

### 2. 命令行版

```bash
python chat.py "Python 里 list 和 tuple 有什么区别？"
```

指定模型：

```bash
python chat.py "你好" --model qwen2.5:0.5b
```

限制回复长度（更省内存）：

```bash
python chat.py "你好" --max-tokens 128
```

## 可选配置

复制 `.env.example` 为 `.env`，可修改默认地址和模型：

```env
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen2.5:0.5b
OLLAMA_SYSTEM_PROMPT=你是 Python 助教，用简洁清晰的中文回答学员的编程问题。
OLLAMA_NUM_CTX=512
OLLAMA_NUM_PREDICT=256
OLLAMA_TIMEOUT=60
```

## 低内存优化说明

- 默认模型 `qwen2.5:0.5b`（约 0.5B 参数）
- 限制上下文 `num_ctx=512`、回复长度 `num_predict=256`
- 每次回答后 `keep_alive=0`，尽快释放模型内存
- 网页版最多保留最近 6 条对话，避免内存持续增长

## 常见问题

| 现象 | 处理 |
|------|------|
| 无法连接 Ollama | 先启动 Ollama 应用，或运行 `ollama serve` |
| 模型未找到（404） | 执行 `ollama pull qwen2.5:0.5b` |
| 内存爆掉 / 电脑卡死 | 换小模型；调低「最大回复长度」；点「清空对话」 |
| 首次提问很慢 | 模型正在加载，属正常现象，稍等即可 |

## 项目结构

```
ollama_chat/
├── app.py            # 网页版入口（Streamlit）
├── chat.py           # 命令行入口
├── ollama_client.py  # Ollama API 封装
├── requirements.txt
└── README.md
```
