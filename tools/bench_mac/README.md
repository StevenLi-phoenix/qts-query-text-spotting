# QTS Core ML 测速（Mac mini M4）

1. 把 `qts_bench_mac.tar.gz` 拷到 Mac，`tar xzf qts_bench_mac.tar.gz && cd qts_bench_mac`。
2. 运行 `caffeinate -i uv run --python 3.12 --with coremltools --with numpy bench.py`（约 15–40 分钟，主要是各算力档的模型编译；Ctrl-C 会汇报已跑完的部分；`--only slimB` 只跑部分包）。
3. 把当前目录下生成的 `results.json` 发回来（终端报错的话附上终端输出）。

## 单图 Core ML：导出 + Mac 核对 + 测速（任意检查点）

固定查询形状的单张 fp16 图（`qts.model.export.SingleQueryGraph`）。换最终权重只改 `--ckpt`（输出目录默认按检查点步数命名 `runs/bench_m4/single_<step>/`）。

1. n8（CPU，不占 GPU）：`OMP_NUM_THREADS=4 .venv-coreml/bin/python tools/bench_mac/export_single.py --ckpt runs/qts_s3/eval_0160000.pt --query "大汉奸陈睿开拍 现招募大汉三名" --frame data/eval/case_p2_tneg/frames/f006028.png --query "Bill's Mun Rocket" --frame data/eval/ksp_subs/frames/ksp_a/004316.png --sizes 1280x736,1120x640,960x544`（只给长度：`--length 16 --spaces 5`；第一个尺寸带参考数据，`--ref-sizes` 可加）。
2. 拷到 mini：`ssh mini mkdir -p /tmp/qts_bench/single && scp -r runs/bench_m4/single_<step>/export tools/bench_mac/bench_single_mac.py mini:/tmp/qts_bench/single/`，核对哈希后在 mini 上（`PATH` 含 `~/.local/bin`）`cd /tmp/qts_bench/single && UV_PYTHON_DOWNLOADS=never uv run --python 3.12 --with coremltools --with numpy bench_single_mac.py --dir export --out result`（CPU_AND_NE / CPU_AND_GPU / ALL 各 300 次 + 30 次预热，记录 `uptime`）。
3. 把 `result/` 拉回 `runs/bench_m4/single_<step>/mac/`，在 n8 上 `.venv-coreml/bin/python tools/bench_mac/compare_single.py --export runs/bench_m4/single_<step>/export --mac runs/bench_m4/single_<step>/mac --out runs/bench_m4/single_<step>/report.json`：两边都经 `qts.model.decode` 解框，输出框数、角点最大偏差（像素，门限 1 px）、match 概率图差，并附耗时表。
