# QTS Core ML 测速（Mac mini M4）

1. 把 `qts_bench_mac.tar.gz` 拷到 Mac，`tar xzf qts_bench_mac.tar.gz && cd qts_bench_mac`。
2. 运行 `caffeinate -i uv run --python 3.12 --with coremltools --with numpy bench.py`（约 15–40 分钟，主要是各算力档的模型编译；Ctrl-C 会汇报已跑完的部分；`--only slimB` 只跑部分包）。
3. 把当前目录下生成的 `results.json` 发回来（终端报错的话附上终端输出）。
