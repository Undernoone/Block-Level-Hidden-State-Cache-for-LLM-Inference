source vllm-env/bin/activate
exec python -m vllm.entrypoints.openai.api_server --model models/Qwen3-$1 --served-model-name qwen --host 127.0.0.1 --port 18001 --max-model-len 4608 --gpu-memory-utilization 0.82 --enable-prefix-caching --block-size 16 --enforce-eager --attention-backend TRITON_ATTN
