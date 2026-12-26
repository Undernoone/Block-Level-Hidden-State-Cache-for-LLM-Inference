# Qwen3-8B 用户问题重放

输入来自 [LMSYS Chatbot Arena Conversations](https://huggingface.co/datasets/lmsys/chatbot_arena_conversations)，用户问题 CC BY 4.0，未打包原文。使用官方训练集单个 parquet，文件名改成 arena.32401.parquet，SHA256 为 3726a6352e9bfc34e206460646f6e5e99bb837751966a671ddd30c7f64e5b06e。脚本按服务器目录布局编写。模型放在 models/Qwen3-8B，tools 环境提供 pyarrow，Transformers 4.57.6。

在服务器项目目录用 vllm-env/bin/python 运行 prep.py 生成 samples2.json。coverage.py 单独分析时间排序后的首轮用户消息，两个毒性标记均未命中，长度最多 4096，Qwen3 聊天模板关闭思考。无跨用户隔离、无驱逐、仅计算完整输入落在旧输入完整块边界的理想机会，未模拟 GPU 缓存容量。输出列为原始行号、长度、是否重复、是否命中历史输入前缀的 16-token 边界。

原生引擎在同一张 RTX 5090 上依次启动，页长 16，最大长度 4608，显存比例 0.82，Triton Attention，关闭 CUDA Graph。vLLM 0.21.0 使用 eager、VLLM_USE_FLASHINFER_SAMPLER=0。SGLang 0.5.12 使用 pytorch sampling 并关闭 piecewise graph。各自以 qwen 为模型别名运行，real.py 参数为端口。首 96 对和长输入组在 vLLM 上分两次执行，长组额外预热 3 次。每条立即重放一次，单并发，贪心解码，最多 16 个输出 token。

v8.jsonl 与 s8.jsonl 各行包含组别、数据行号、输入长度、首次和重复的结果。每个结果依次为首次非空文本毫秒、总毫秒、输出文本 SHA256。stats.py 接收结果文件路径，输出各组数量、对齐数、文本不一致对数，然后按首次和重复各一行列出有效数、首文本 P50、P95、总耗时 P50。

独立运行 replay.py 测试 Transformers 原型。replay.jsonl 各列为行号、长度、写入耗时、回放耗时、末块重算耗时（同步墙钟毫秒）、贪心首 token 相同、强制生成 16 个 token 相同、重算相对完整前向 logits 最大绝对误差。回放相对完整前向的 logits 逐值检查。基于单请求的 DynamicCache，未接入两个服务端。
