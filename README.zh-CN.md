# QTS：按查询字符串在视频里定位文字

[English](README.md) · 中文

QTS（Query-conditioned Text Spotting）是一个单段端到端模型：输入视频帧和一个查询字符串，输出该字符串在画面上每次出现的四角点框、分数和跨帧轨迹。模型从头训练，不加载任何外部预训练权重，训练数据以合成为主，真实录像只做评测。

用途是对指定文字打码或替换：屏蔽录像里的玩家名，或者给被作者做过动画（甩飞、旋转、缩放、透视）的字幕嵌字翻译，逐帧拿到原文的四角点后把译文贴回去。规格和取舍见 `docs/DESIGN.md`，变更见 `CHANGELOG.md`。

## 目录

1. [环境](#环境)
2. [快速开始：给视频打码或替换](#快速开始给视频打码或替换)
3. [匹配语义](#匹配语义)
4. [训练](#训练)
5. [评测](#评测)
6. [部署到 Mac (CoreML)](#部署到-mac-coreml)
7. [已知局限](#已知局限)
8. [目录结构](#目录结构)

## 环境

用 uv 管理，Python 3.12（`pyproject.toml` 要求 `>=3.12,<3.13`），依赖锁在 `uv.lock`（torch 2.15、CUDA 构建）。

```bash
uv sync                      # 创建 .venv，按 uv.lock 安装
uv sync --extra dev          # 加 pytest / ruff / black / isort
source .venv/bin/activate
```

另有两个独立环境，都不在 git 里，只在对应功能用到时才需要：

| 环境 | 用途 | 内容 |
|---|---|---|
| `.venv-ocr` | OCR 流水线基线（`qts.eval ocr-baseline`、`tools/final_eval.py` 的基线、`tools/label_sub/ocr_clip.py`） | Python 3.12，`rapidocr`、`onnxruntime-gpu`、numpy、opencv、shapely、pyyaml 等；模型文件放 `data/ocr_models/`（PP-OCRv4/v5/v6 的 onnx）。解释器路径可用环境变量 `QTS_OCR_PYTHON` 覆盖 |
| `.venv-coreml` | 导出 CoreML 包（`tools/bench_mac/export.py`） | torch 2.7.0（CPU）+ coremltools 9.0，外加 opencv-python-headless、pillow、scipy 以便 `import qts`。coremltools 9.0 只测到 torch 2.7，所以不用主环境的 torch 2.15 |

测试：`pytest`（`pyproject.toml` 里 `testpaths = ["tests"]`，标记 `unit` / `integration`）。

## 快速开始：给视频打码或替换

前提：有一个训练好的权重（`runs/<name>/final.pt` / `best.pt`，权重不在 git 里）和一个源视频。下文以最终权重 `runs/qts_s3/final.pt` 为例。

流程是「检测 → 成品」两步（跟踪、补洞、平滑、边距在第二步里自动做）；`qts.track` 是可选的中间步骤，用来单独看轨迹或打分。**一条命令从视频到成品**：`tools/e2e_demo.sh`（下面最后给出）。

### 1. 检测：`qts.video`

```bash
python -m qts.video --video in.mp4 --ckpt runs/qts_s3/final.pt \
    --query "玩家名" --query "另一个要打码的串" \
    --out out/dets.jsonl --device cuda
```

- 查询用 `--query`（可重复）或 `--queries-file`（JSON 数组，或每行一个查询）。
- `--device` 默认是 `cpu`（为了不抢训练的 GPU），要快就加 `--device cuda`。
- `--start` / `--end`（秒）只处理一段；`--stride N` 每 N 帧跑一次模型，其余帧由后面的跟踪补插。
- 输出 `out/dets.jsonl`：每个（帧，查询）一行，含 `frame`、`pts`（源文件里的时间戳）、`cut`（镜头切换分数，>=1.0 算切镜）、`size`（源视频宽高）、`dets`（四角点、分数）和 `ms`。同时写 `out/dets.jsonl.timing.json`（解码、缩放、主干、查询头、后处理各阶段耗时）。
- **输入尺寸**：`--input-size auto|native|WxH`，默认 `auto`。源帧比 1280×720 大时先按比例缩进 1280×720 再推理（只缩不放，竖屏用 720×1280），所以 1080p 源实际在 1280×720 上跑；`dets.jsonl` 里的四角点始终是**源视频像素坐标**。`native` 在源分辨率上直接跑，`WxH` 缩进指定框（例如 `960x544`，更快，精度要自己评估）。
- **分数阈值在哪调**（默认值按最终权重的分数分布定：真匹配大多 0.9 以上，最难的模糊、重叠、淡出实例在 0.3–0.5，场景里的误检从 0.3 起）：
  - `--min-score`（默认 0.3）：检测阶段，连通域分数低于它就不输出。`--bin-thr`（默认 0.3）是匹配图二值化阈值。
  - 跟踪阶段（`qts.track` 和 `qts.apply` 共用同一组配置）：`tracker.high_score`（默认 **0.4**；`qts.apply replace` 默认 0.6）以上的检测才能起新轨迹，`tracker.low_score`（默认 0.15）到 high 之间的只能延长已有轨迹；后处理 `post.iso_score`（默认 0.6）以下且孤立的检测会被丢掉。用 `--set tracker.high_score=0.5 --set post.iso_score=0.4` 这样的写法覆盖。
  - 打码优先保召回：起轨 0.4（案例视频里 0.4–0.5 的真实例是远处的 3D 名牌，起轨 0.5 会整条漏掉；0.3 则开始在场景里起假轨迹）；替换会把译文贴在画面上，一次误检比漏一次更难看，所以起轨 0.6。想多盖就把 `--min-score` 和 `tracker.high_score` 一起调低；想压近似串误报就调高。
  - **多个查询一起跑**时有跨查询仲裁：两个不同查询的检测落在同一处文字上（四边形 IoU ≥ `tracker.xq_iou` 0.5），且一个的分数比另一个高 `tracker.xq_margin`（0.05）以上，低的那个丢掉。`Bill's Mun Rocket` / `Bob's Mun rocket` 这类相近字幕互相命中（互相 0.3–0.9，真串 0.97）靠这条消解；两个分数相近的查询（确实在同一行上）都保留；`--set tracker.xq_iou=0` 关掉。单查询时没有对手，近似串仍按模糊匹配语义命中。
  - **边距**（`post.*`，打码用，漏一帧就是露出）：`margin_px` 1.5（720 行画面为基准，按视频高度缩放，1080p 源是 2.25 px）+ `margin_h` / `margin_w` 各 0.05 倍字高（上下 / 左右两端）+ 运动量项（`margin_motion` 0.5 倍帧间位移，封顶 0.3 倍字高）；首尾各外扩 `head_extend` / `tail_extend` 2 帧，补洞最长 `max_fill_gap` 10 帧。案例视频（14 px 高的小字）上整条流程打码的盖住率 ≥90% 的占比 100%、溢出约 28%；只用裸框是 77%，只外扩 2 px 才到 100%（最差实例 90%），默认边距的最差实例 92%。
- `--scales 1.0,0.5` 多尺度推理，约 1.7 倍耗时，仅供离线使用；`qts.video` 没有 `--verify`（分段核对只在 `qts.infer` 里）。

### 2. （可选）跟踪：`qts.track`

```bash
python -m qts.track --pred out/dets.jsonl --out out/tracked.jsonl
```

做跨帧关联（ByteTrack 式两轮匹配）、补洞、时间平滑、首尾外扩和安全边距，写出带 `track_id` 的预测 JSONL，供 `qts.eval score` 打 IDF1 和抖动。`--no-post` 只关联不后处理，`--index` 给没有时间戳的评测集提供时间。

注意：`tracked.jsonl` 不带 `pts` / `cut` / `size`，**不要把它交给 `qts.apply`**。`qts.apply` 内部自己做同一套跟踪和后处理，输入用 `dets.jsonl`；想只拿最终多边形不渲染，用 `qts.apply export`（下面）。

### 3. 成品：`qts.apply mask|replace`

```bash
# 打码：多边形马赛克（也可 --style blur | fill）
python -m qts.apply mask --video in.mp4 --pred out/dets.jsonl --out out/masked.mp4 --style mosaic

# 替换：译文按跟踪到的四角点（位置、大小、角度、透视）贴回去
python -m qts.apply replace --video in.mp4 --pred out/dets.jsonl --out out/replaced.mp4 \
    --replace "Bill's Mun Rocket=比尔的登月火箭"
```

- 输入是 `qts.video` 的 `dets.jsonl`（只处理 `--query` 指定的查询；替换时取 `--replace` 的键），输出是 libx264 编码的视频，原音轨直接拷贝（`--audio copy|aac|none`）。输出帧保持源视频的时间戳，变帧率也一样。
- 打码只填多边形，不画外接矩形；形状、边距、轨迹平滑都来自跟踪后处理。`--debug` 在成品上叠画四角点和 track id，`--save-traces` 把后处理后的逐帧四角点写出来。
- 打码常用项：`--block`（马赛克格子相对字高的比例）、`--blur-sigma`、`--fill-color R,G,B|mean`、`--feather`。
- 替换常用项：`--replace QUERY=TEXT`（可重复）、`--erase inpaint|blur|bar|none`、`--font`、`--color`、`--outline`、`--fit contain|stretch`、`--align left|center|right`、`--opacity`。译文的字高（含描边）填满四角点的高度；擦除的是不带安全边距的四边形外扩 `erase_pad`，成行的文字（宽高比 ≥1.5）在四边形自己的坐标系里按上下两侧的像素逐列插值填补，不会把左右邻居的颜色拖进来；长查询里嵌着的短查询（`Bill` 在 `Bill's Mun Rocket` 开头）只写长的那个。译文不跟随原字幕的淡入淡出（始终不透明）。
- **只导出最终多边形、不渲染**：`python -m qts.apply export --video in.mp4 --pred out/dets.jsonl --save-traces out/traces.jsonl`，跟踪、补洞、平滑、边距和 `mask` / `replace` 完全相同；加 `--eval-root DIR --eval-pred pred.jsonl [--eval-scale S --eval-clip CLIP]` 还会把多边形按评测集图像的时间 `t` 写成预测文件，直接给 `qts.eval score`（`--thr 0.001`，每个多边形都算）。整条流程的评测脚本是 `tools/e2e_eval.py`（盖住率、漏掉数、负帧误打码、溢出、ID 切换、抖动；`--variant` 一次比多组参数）。

### 一条命令：`tools/e2e_demo.sh`

```bash
tools/e2e_demo.sh --video in.mp4 --out runs/final/e2e/demo --query "玩家名" --start 200 --end 215    # 马赛克
tools/e2e_demo.sh --video in.mp4 --out runs/final/e2e/demo --mode replace --replace "Bill's Mun Rocket=比尔的 Mun 火箭"
```

检测、跟踪和渲染三步串起来；`--out` 目录里有 `dets.jsonl`、`traces.jsonl`（渲染实际用的逐帧多边形）、`out.mp4` 和两步的日志。可选 `--ckpt`（默认 `runs/qts_s3/final.pt`）、`--device`（默认 `cuda`）、`--style`、`--min-score`、`--set`。
- 编码：`--crf`、`--preset`、`--codec`、`--enc-threads`。轨迹：`--no-track`（每个检测各自成一条一帧的轨迹，不做任何后处理）、`--no-post`、`--set GROUP.FIELD=VALUE`。

### 单张图或评测集推理：`qts.infer`

```bash
python -m qts.infer --ckpt runs/qts_s3/best.pt --root data/eval/ksp_subs --out /tmp/pred.jsonl --quick-eval
```

`--root` 是评测集目录（`index.jsonl` + `frames/`，格式见[评测](#评测)），查询取自 `index.jsonl` 里每张图的 `queries`；`--device` 有 CUDA 时默认 `cuda`；`--limit N` 只跑前 N 张；`--scales`、`--bin-thr`（默认 0.3）、`--min-score`（默认 0.3）同 `qts.video`；`--verify chunks` 把长查询切成短段再核对一遍来压「差一个字」的误报（离线选项，耗时随查询长度成倍增加，选项见 `--verify-opts`）。输出是和 `qts.video` 同格式的预测 JSONL（每个（图，查询）一行）。

本仓库没有「单张图 + 一个字符串」的专用命令；对单张图推理的做法是造一个只有一行的评测集（`qts.io.EvalItem`）再用 `qts.infer`。

## 匹配语义

细则和判据在 `docs/DESIGN.md` 第 1 节，这里是用户视角的几条。

- **子串匹配**：查询是屏幕上某一行文字的连续子串，区分大小写，逐字符相等；空格算字符但没有字形。
- **框只盖匹配的字符**：只遮名字本身，不是整行。同一帧出现多次就输出多个框。
- **模糊匹配**：查询和屏幕上的某串只差**一处编辑**（替换一个字、形近字、相邻两字换位、多一个字、少一个字），且屏幕上那串有 **6 个以上有墨字符**时算命中，框是屏幕上那个串的框。更短的串差一个字不命中（短词差一个字就是另一个词，要一起打码就把变体单独作为一个查询）。差得多的串不命中：相差 `max(3, 有墨字符数的 20%)` 处编辑及以上仍是负例，相差 2 处的行为不作约束。
- **跨行**：同一段文字折成多行（字幕、聊天消息）时，查询可以跨换行匹配，每一行上的那一段各出一个框。
- **截断**：屏幕行是查询的前缀且后面跟省略号（`…` / `...`）时，可见前缀覆盖查询有墨字符的 60% 以上算命中，框盖可见前缀。
- **遮挡**：查询有墨字符可见比例在 60% 以上算命中，框盖可见字符。
- **读不清的不算**：字高小于约 6px、或淡到几乎看不见的出现处，评测时当作忽略区域。

输出的框是四角点（阅读顺序左上、右上、右下、左下），可以直接填充多边形，也可以求单应矩阵贴图。帧级「是否包含」是该查询最高实例分数过阈值。

## 训练

训练在一台有 16 GB 显存 NVIDIA GPU 的机器上跑；长训练进程启动后要防止机器自动挂起。

### 数据准备

数据都不进 git，放在 `data/` 下（路径可用环境变量 `QTS_DATA` 改）。

| 脚本（`tools/fetch/`） | 做什么 | 产物 |
|---|---|---|
| `fonts_gfonts.sh`、`fonts_releases.sh`、`fonts_curate.py` | 下载开源字体并按 cmap 实测覆盖整理，划分 train / heldout | `data/fonts/`、`data/fonts/manifest.jsonl` |
| `corpus_download.sh`、`corpus_build.py`、`confusables_build.py` | 下载并整理文本语料（维基标题、Tatoeba、弹幕、用户名等）和形近字组 | `data/corpus/*`（说明见 `data/corpus/README.md`） |
| `corpus_ui_download.sh`、`corpus_ui_build.py` | 从开源游戏的本地化文件抽 UI 文案（中英俄日） | `data/corpus/ui_strings_*.txt` |
| `bg_lumine.py`、`bg_youtube.py`、`bg_build.py`、`bg_run.sh`、`bg_qa.py` | 构建背景 clip 库（Lumine2-data 经 HTTP Range 取片段，YouTube 补充；按游戏整体划 heldout；QA 出拼图） | `data/bg/clips/`、`data/bg/manifest.jsonl` |
| `pubeval_lsvt.py`、`pubeval_ic15.py`、`pubeval_hiertext.py`、`pubeval_overlay.py` | 把公开真实场景文字数据集转成评测集；overlay 把真值画回图上做目检 | `data/eval/lsvt_1k`、`ic15_500`、`hiertext_500` |

`bg_*` 脚本用 `uv run --no-project --with requests --with numpy python tools/fetch/bg_*.py` 运行（`bg_run.sh lumine|youtube|build` 是可续跑的总入口）。下载来的内容一律当不可信数据，只解析、不执行。评测视频和 heldout 游戏、heldout 字体不进训练；`assets/kaorou-p2/p2_src.mp4` 是评测视频，绝不进训练数据。

### 合成数据

`src/qts/synth/` 的 `SynthGenerator` 在背景视频帧上叠字（多种游戏 UI 版式和文字样式、字幕动画式的运动、折行段落、超大/超长/旋转的作者字幕），整段过真实的 H.264 编码（yuv420p、低码率、偶尔二次编码）后返回帧和逐帧标签；`sample_queries` 按匹配语义造正例和各类近似负例。训练时在线生成，不预先落盘。配置里的 `data.generator_cfg`、`data.query_sampler_kwargs` 可以改生成参数（例如 `fuzzy_min_len`、旋转字幕概率）。

调试合成器：

```bash
python tools/synth/preview.py --out /tmp/synth_preview --n 6 --T 3      # 渲染带标签的样例
python tools/synth/preview_captions.py --out /tmp/synth_caps --n 4      # 大/长/旋转字幕的标签核对
python tools/synth/dist.py --n 400 --workers 4                          # 帧级字号/长度/旋转分布
python tools/synth/bench.py --n 40 --T 3                                # 生成吞吐
python tools/synth/make_val.py --out data/val/synth_heldout             # 固定种子的合成验证集（heldout 字体 + heldout 背景）
```

### 开训

```bash
python -m qts.train --config configs/qts_work.yaml              # 新训练
python -m qts.train --config configs/qts_work.yaml --resume auto   # 中断后从 <out_dir>/last.pt 继续
python -m qts.train --config configs/qts_work.yaml train.steps=2000 data.num_workers=8   # section.key=value 覆盖
python -m qts.train --config configs/qts_work.yaml --init runs/qts_s2/step_0004000.pt    # 只取权重，开新的学习率计划
```

- `configs/qts_work.yaml` 是当前主配置（部署分辨率档、`w_geo` 3、混合尺度训练视图：`crop640` 与整帧 736×1280 各占一半步数，180k 步，输出目录 `runs/qts_s3`）。其余配置是历史阶段：`qts_base.yaml` / `qts_s1.yaml` 第一阶段，`qts_verify.yaml` 加链式核对，`qts_student.yaml` 蒸馏学生网络（默认关闭，不属于交付形态）。每个配置文件头部的注释写了它的接续命令和改动理由。
- `--init` 用于从前一阶段的权重接续（例如 `qts_work.yaml` 头部写的 `--init runs/qts_s2/step_0004000.pt`）；`--resume` 恢复完整训练状态。续训时配置变化会记录成 diff，旧的 `config.yaml` 另存为 `config.before_step*.yaml`。
- AMP + channels_last、EMA、线性预热 + 余弦衰减、`SIGTERM` 时写 `last.pt` 后退出。
- **训练内评测**：每 `train.eval_every` 步用 EMA 权重预测 `train.eval_sets`（默认含 `data/val/synth_heldout`、`data/eval/case_p2_tneg`、`data/eval/ksp_subs`），内置快速指标和 `qts.eval` 都写进日志和 TensorBoard。
- **产物**在 `train.out_dir`（`qts_work.yaml` 里是 `runs/qts_s3/`）：`last.pt`、`best.pt`（按训练内评测挑出）、周期性 `step_*.pt`、`eval_<step>.pt`（`keep_eval_ckpts: true` 时每次评测都留，最终权重按硬线指标从中挑）、`config.yaml`、`train.log`、`tb/`（TensorBoard）、`eval/`（各次评测的预测和报告）。
- 把主干放宽并保持函数不变：`python -m qts.model.widen --ckpt ... --out ... c8=160 c16=320 f8=160`（用法见 `configs/qts_work.yaml` 头部）。

## 评测

### 评测集格式

目录里放 `index.jsonl` 和 `frames/`。`index.jsonl` 每行一个 `EvalItem`：`image`（相对 `frames/` 的路径）、`clip`、`frame`、`t`、`queries`（每个查询含 `text`、`spans`（四角点、逐字符 `char_quads`、`track_id`）、`ignore_spans`、`neg_kind`）、`ignore`、`meta`。读写用 `qts.io.read_index`。预测文件是 JSONL，每个（图，查询）一行：`image`、`query`、`dets`（`quad`、`score`、`track_id`）、`ms`。所有检测器（本模型、OCR 基线、旧结果）都转成这种格式，由同一套代码打分。

现有评测集（`data/eval/`，评测专用、不进训练）：

| 集合 | 内容 |
|---|---|
| `case_p2`、`case_p2_neg`、`case_p2_tneg` | 案例录像的人工核对帧（含两个难例窗口）；`_neg` / `_tneg` 是加了近似负例查询的版本 |
| `ksp_subs` | 被做了动画的内嵌字幕（甩飞、缩放、旋转、淡入淡出），逐帧标注，说明见 `data/eval/ksp_subs/README.md` |
| `lsvt_1k`、`ic15_500`、`hiertext_500` | 公开真实场景文字数据集转成的「按文字查询」评测集 |
| `data/val/synth_heldout` | 合成验证集（heldout 字体和背景，固定种子） |

### 打分

```bash
python -m qts.infer --ckpt runs/qts_s3/best.pt --root data/eval/ksp_subs --out /tmp/pred.jsonl
python -m qts.eval score --eval data/eval/ksp_subs --pred /tmp/pred.jsonl --out /tmp/ksp.json --name qts --thr 0.5
python -m qts.eval compare /tmp/ksp.json other.json --op fixed --format md     # 多份报告并排
```

`score` 报：IoU 0.5 / 0.7 下的 P/R/F1 和 AP、匹配框的角点误差（均值和 P90，单位是字高）、同一轨迹上的帧间抖动、打码口径的覆盖率与溢出率、IDF1、按负例种类拆开的误报率。常用选项：`--thr`（固定分数阈值，默认 0.5）、`--group-by`、`--only-query`、`--no-tracking`、`--limit`。

`--fuzzy-min-len`（默认 0）：设为 6 时，查询串与屏幕上某个 6 个以上有墨字符的串只差一处编辑的负例不计入误报，它们的命中率另报；默认 0 是把它们都当负例计。训练内评测用的是 6。

其他子命令：`ocr-baseline`（OCR 流水线基线：RapidOCR + 模糊子串匹配，需要 `.venv-ocr`）、`add-negatives`（给只有正例的评测集补近似负例和他图串）、`convert-old`（旧检测器结果转预测格式）。

### 最终评测与诊断

```bash
python tools/final_eval.py --ckpt runs/qts_s3/best.pt --name s3_best --out runs/final/s3_best [--device cuda] [--sets case_p2,ksp_subs]
```

对每个评测集预测、打分，并与 OCR 基线放在同一口径下比较，输出 `report.md`（硬线判据在前）、`summary.json`、`scores/<set>/<detector>.{json,txt}` 和日志；`--device` 默认 `cuda`，`--thr` 是硬线数字用的固定阈值，`--no-baselines` 只评模型，`--limit N` 做冒烟。硬线判据（框要画准）见 `docs/DESIGN.md` 第 0 节。注意 `final_eval.py` 调用打分器时没有传 `fuzzy_min_len`，所以它把一处编辑的近似串按负例计误报。

#### 结果

最终权重是第 18 万步的 EMA 权重（训练产物 `runs/qts_s3/final.pt`，不在 git 里）。完整报告由 `tools/final_eval.py` 生成，在 `runs/final/qts_final_180k/report.md`；端到端流程的评测在 `runs/final/e2e/`（`tools/e2e_eval.py`）。下面是 2026-12-09 的数字，固定阈值 0.5、模糊匹配口径（`--fuzzy-min-len 6`）。

硬线（框要画准）在两个真实评测集上：

| 指标 | 线 | 案例视频目标名字（人工标注，280 个实例，字高约 14 px） | KSP 字幕（13 条，1090 个实例，字高 22–141 px） |
|---|---|---:|---:|
| 角点误差均值 / P90（倍字高） | ≤0.10 / ≤0.20 | 0.098 / 0.149 | 0.089 / 0.151 |
| F1@IoU0.5 − F1@IoU0.7 | ≤0.05 | 0.004 | 0.000 |
| 帧间抖动均值（倍字高） | ≤0.02 | 连续帧样本只有 4 对，不作数 | 0.008 |
| 盖住 ≥90% 的目标占比：裸框 / 外扩 1 px / 外扩 2 px | 外扩后 ≥99% | 77.1% / 98.6% / 99.6% | 99.6% / 99.8% / 99.9% |
| 精确率 / 召回 | | 1.000 / 0.996 | 0.963 / 0.999 |

- 整条流程（检测 → 跟踪 → 默认边距，即 `qts.apply mask` 实际填充的多边形）：案例视频 280 个目标实例全部盖住 ≥90%（最差 92.4%），没有漏掉的实例，239 个无目标帧里有 1 帧被打码（轨迹尾部的 2 帧延伸）；KSP 13 条字幕在 655 帧上全部盖住 ≥90%，没有漏帧，轨迹没有断，帧间抖动均值 0.005 倍字高。小字的代价是溢出：案例视频打码面积里约 28% 不属于目标名字。
- 对比 OCR 流水线基线（RapidOCR + 模糊子串匹配，同一打分器）：KSP 上 AP@IoU0.7 是 0.999 对 0.114（`runs/final/qts_final_180k/report.md`；更早的第 7 万步那次运行里基线是 0.138）；案例视频目标名字的一处编辑变体命中率 93.3% 对 75.4%；基线在 GPU 上每帧约 150 ms。
- 屏幕 UI 文字和字幕以外的文字不在能力范围内：合成留出集 AP@IoU0.5 0.807，公开的场景文字集 LSVT / ICDAR2015 / HierText 上召回只有 0.53 / 0.52 / 0.28，硬线全部不过。
- `data/eval/case_p2` 里目标名字以外的查询真值是 OCR 自动生成的（框把名字旁的图标也框了进去），只用于次要统计，不用于判框准不准。

`tools/diag/` 诊断工具：

| 工具 | 作用 |
|---|---|
| `by_query.py` | 按查询看框质量：命中率、覆盖率、边缘误差（以字高计） |
| `chain_sep.py` | 链式核对图把真串和各类一处编辑的变体分开到什么程度 |
| `decode_grid.py` | 同一权重下对解码参数网格（logit 平移、`bin_thr`、`score_mode`）逐个解码并打分 |
| `grid_table.py` | 把 `decode_grid.py` 的输出汇成表 |
| `shift_match_bias.py` | 一次性给权重的匹配 logit 加常数偏移（重新校准） |

真实评测集的制作工具：`tools/label/`（案例录像的预标注、审阅包、合并结果，规范见 `tools/label/REVIEW_GUIDE.md`）和 `tools/label_sub/`（字幕逐帧标注：OCR 种子 → 贴墨 → 时间插值 → 复核，产出 `data/eval/ksp_subs`）。

## 部署到 Mac (CoreML)

最终推理机是 Mac mini M4（神经引擎，CoreML fp16）。

- **单图导出**：`src/qts/model/export.py` 的 `SingleQueryGraph(model, length, qmask, qink)` 把「帧编码器 + 查询头」合成一张静态图，输入 `image (1,3,H,W)`（0..255 浮点，H、W 为 32 的倍数）、`tok`、`q`，输出 `(1,13,H/4,W/4)`（匹配 logit + 12 个几何通道）。`tok` / `q` 是 `QTSModel.encode_queries` 的输出，每个查询串算一次。查询长度和空格位置在建图时固定；图用 `torch.jit.trace` 追踪后再转 CoreML。这个模块是库，没有命令行入口；用法可参考 `tests/model/test_export.py`。
- **测速套件**：`tools/bench_mac/`。在 `.venv-coreml` 里运行 `tools/bench_mac/export.py`（`--only`、`--skip-numerics`、`--numerics-only`）导出一批 `.mlpackage` 到 `tools/bench_mac/dist/`（含主干在多个分辨率和瘦身变体下的包、查询头包），`tools/bench_mac/verify_dist.py` 在没有 CoreML 运行时的机器上检查这些包（形状、fp16 输入输出），`tools/bench_mac/pack.sh` 把 `dist/` 和 `bench.py` 打成 `/tmp/yolo-ocr-bench/qts_bench_mac.tar.gz`。拷到 Mac 上解压后：

  ```bash
  caffeinate -i uv run --python 3.12 --with coremltools --with numpy bench.py
  ```

  `bench.py` 对每个包在各计算单元（`ALL`、`CPU_AND_NE`、`CPU_AND_GPU`、`CPU_ONLY`）上预热后跑 60 次取中位数和 P90（`--runs`、`--warmup`、`--only`、`--units`、`--budget`），写 `results.json`。一次实测的原始记录在 `runs/bench_m4/`。
- **单图导出 + Mac 核对 + 测速**（任意检查点，命令见 `tools/bench_mac/README.md`）：`tools/bench_mac/export_single.py`（n8，`.venv-coreml`）→ `bench_single_mac.py`（Mac）→ `compare_single.py`（n8，比较 CoreML 与 PyTorch 解出的框）。
- **M4 实测耗时**（最终权重，2026-12-09，`runs/bench_m4/single_180000/`；神经引擎，CoreML fp16，`SingleQueryGraph` 单张图，每档 300 次取中位数 / P90；只含一次检测，不含解码、缩放和跟踪）：

  | 网络输入 | 15 字查询 | 17 字查询 |
  |---|---:|---:|
  | 1280×736 | 13.9 / 14.0 ms | 14.3 / 14.4 ms |
  | 1120×640 | 10.3 / 10.4 ms | 10.5 / 10.6 ms |
  | 960×544 | 7.3 / 7.4 ms | 7.3 / 7.4 ms |

  GPU 档（`CPU_AND_GPU`）在 1280×736 约 31 ms。CoreML 与 PyTorch 在同一帧上解出的框数相同，角点最大偏差 0.23 px。同一结构拆成「主干 + 查询头」两张图时 1280×736 为 22.6 ms，多出来的是两图之间的内存搬运。

### 运行时：`qts.spot` + 多查询 Core ML 图

给其他程序调用的入口是 `python -m qts.spot`：输入视频、一组查询串和若干时间窗，输出最终的逐帧多边形（跟踪、补洞、平滑、打码边距都已做完），格式是带版本号的 JSONL（`qts.spot/1`，第一行是 header，之后每个有多边形的帧一行；字段说明在 `src/qts/spot.py` 的模块文档里）。

```bash
python -m qts.spot --video in.mp4 --ckpt runs/qts_s3/final.pt --queries-file words.json \
    --window 120:150 --window 300:330 --out spot.jsonl          # --backend auto|coreml|torch
```

- **Core ML 多查询图**（`qts.coreml_runtime`，`--backend auto` 在 macOS 上的首选）：整份查询列表编成一张静态图（`qts.model.export.MultiQueryGraph`），帧编码器每帧只跑一次，所有查询头都留在神经引擎上。图按（权重哈希、查询列表、输入尺寸）缓存在 `$QTS_COREML_CACHE`；新列表第一次用时导出（1 个查询约 8 s，45 个约 3 分钟），编译好的 `model.mlmodelc` 固定存放，同一账号之后的新进程加载约 0.4 s（第一次加载要做神经引擎编译，45 个查询约 60 s）。Core ML 不可用时自动退回 PyTorch（MPS / CPU），header 的 `fallback` 写明原因。
- **Mac mini M4 实测**（最终权重，720p 案例视频，1280×736 输入）：

  | 查询数 | Core ML 神经引擎 | Core ML GPU | PyTorch MPS |
  |---:|---:|---:|---:|
  | 1 | 22.5 ms/帧（端到端含解码 43 帧/秒） | 39.7 ms | 69 ms |
  | 45（一份敏感词表的大小写变体） | 210 ms/帧 | 275 ms | 约 520 ms |

  每多一个查询，神经引擎多约 4.3 ms、MPS 多约 10 ms；神经引擎和 GPU 在两个线程里同时跑并不重叠（实测两者串行），所以不拆分。和 PyTorch 在同一帧上检出的框数相同，角点最大偏差 0.09 px。
  int8 也试过（单查询图，案例视频 105 帧）：只量化权重不提速（21.9 ms），检出数只有 48% 的帧与 PyTorch 一致；权重和激活都量化（W8A8，24 帧校准）只快 5%（21.3 ms），角点偏差 P95 从 0.06 px 涨到 2.3 px，对 14 px 的小字不可接受。所以部署用 fp16。
- **安装**：`deploy/mac/install.sh [--prefix DIR] [--python-dir DIR]` 建 Python 3.12 环境（`deploy/mac/requirements.txt`：torch 2.7.0 + coremltools 9.0 + numpy 2.2.6；coremltools 9.0 转不了 torch 2.15 的追踪图，numpy 2.5 起它依赖的标量转换会报错），从 Hugging Face `Steven10429/qts-query-text-spotting` 按固定版本下载权重和查询字形字体（逐个校验 sha256），写出包装命令 `<prefix>/bin/qts-spot`，并自检字形指纹与权重一致。
- **字体**：查询字形用固定字体栈（Debian/Ubuntu 的 `/usr/share/fonts` 路径）。没有这些包的机器把同一批文件（HF 仓库的 `fonts/` 目录）放在某处，设 `QTS_FONT_ROOT` 指过去；指纹只看文件名、大小和内容，与路径无关。

## 已知局限

- 查询最长 64 个字符，超出的部分会被截断（日志里有警告）。
- CoreML 图的查询长度和空格位置在导出时固定；换一个形状的查询要另导一张图，`tok` / `q` 才是运行时输入。
- 短串（少于 6 个有墨字符）差一个字不做模糊匹配，会被当成另一个串。
- 链式核对对「相邻两字换位」「少一个字」没有区分力（在案例视频、第 7 万步权重上，真串对改动串的 AUC：换位 0.51、删字 0.52）；按模糊匹配语义这不算缺陷，也不为此改结构。想压近似串误报就调高分数阈值。
- 竖排堆叠（每个字正立、从上往下排）的文字不在训练分布内。
- 只适用于屏幕上的 UI 文字和字幕；街景、文档等场景文字不在训练分布内（见「结果」）。
- 旋转 90° 的大字能检出并全部盖住，但框偏松（KSP 的竖排标签框内约 77% 是文字）。
- 14 px 级的小字裸框每边有约 1 px 的误差，打码靠默认边距（720p 下 1.5 px + 字高的 5%）补足；替换文字时这个误差会体现在位置上。
- 长查询对「只差一个字」的串分数偏高（分数大致随匹配字符的占比走）；`--verify chunks` 能压，但耗时随查询长度成倍增加，只用于离线。
- 多尺度推理和分段核对超出实时预算，默认关闭。
- 跨帧关联目前是检测之后的 tracking-by-detection（`qts/track.py`）；网络内的时序模块没有并入交付形态。
- 数据（`data/`）、权重（`*.pt`）、训练产物（`runs/`）、案例素材（`assets/`）都不在 git 里；克隆下来的仓库需要自己准备数据和权重。

## 目录结构

```
src/qts/
  types.py, io.py     数据契约和文件格式（模块之间只通过它们交换数据）
  synth/              合成器：背景、字体、版式、字幕动画、编码退化、查询采样
  data/               训练数据集、字形渲染、增强、监督目标
  model/              主干、字形查询编码、对齐 + 聚合头、链式核对、解码、损失、导出、加宽、蒸馏
  train.py            训练入口
  infer.py            图像/评测集推理（Predictor）
  video.py            视频流式推理 -> dets.jsonl
  track.py            跨帧关联与轨迹后处理
  apply.py            打码 / 替换成品
  verify.py           长查询的分段核对（离线）
  eval/               打分器、OCR 基线、负例扩充、旧结果转换
configs/              训练配置
tools/
  fetch/              字体、语料、背景 clip、公开评测集获取脚本
  synth/              合成器预览、分布统计、验证集生成
  label/, label_sub/  真实评测集标注工具
  diag/               诊断工具
  bench_mac/          CoreML 导出与 Mac 测速套件
  final_eval.py       一条命令的最终评测
  e2e_eval.py         检测 → 跟踪 → 边距整条流程的评测（打码口径）
  e2e_demo.sh         视频 → 打码 / 替换成品的一条命令
tests/                单元和集成测试
docs/DESIGN.md        设计规格
CHANGELOG.md          变更记录
data/ runs/ assets/   数据、训练产物、案例素材（不进 git）
```

## 致谢

- 模型设计、训练与评测：借助 Claude Fable 5.2（Anthropic）和 Gemini（Google）两个编程 agent 完成。
- 宣传片（脚本、画面、配音、音乐）：Claude Opus 5.5（Anthropic）。
- 素材：Kerbas 的 KSP 视频《Can you Beat KSP Science Mode in 10 Kerbal Days?》（YouTube）；War Thunder 游戏录像（Gaijin Entertainment），只用于评测。

## 许可证

代码和权重：[MIT](LICENSE)。Hugging Face 上存档的查询字形字体沿用各自的许可证（Noto 为 SIL OFL 1.1，DejaVu 为 Bitstream Vera 许可证，全文见 `fonts/LICENSES/`）。
