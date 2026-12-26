source sglang-env/bin/activate
exec python -m sglang.launch_server --model-path models/Qwen3-$1 --served-model-name qwen --host 127.0.0.1 --port 18002 --context-length 4608 --mem-fraction-static 0.82 --page-size 16 --disable-cuda-graph --disable-piecewise-cuda-graph --attention-backend triton --sampling-backend pytorch
