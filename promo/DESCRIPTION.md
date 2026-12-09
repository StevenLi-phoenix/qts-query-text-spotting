# Upload texts (Bilibili / YouTube)

Files: `out/qts_promo_zh.mp4` + `out/qts_promo_zh.srt` + `out/cover_zh.jpg` (Chinese), `out/qts_promo_en.mp4` +
`out/qts_promo_en.srt` + `out/cover_en.jpg` (English). Every number below is in `SOURCES.md`.

## 中文

**标题**：QTS：给一串字，逐帧找出它在视频里的每一处｜从零训练的查询式文字定位模型

**简介**：

一段游戏录像因为画面里一个违规的玩家名，被平台审核退回了三次。名字只有 14 像素高，被压缩糊成一片，还和别的名牌叠在一起，现成的 OCR 一次次漏掉它。

QTS（Query-conditioned Text Spotting）换了个问法：不读整个画面，只问「这串字在哪」。查询串渲染成字形编码一次，画面过一遍卷积主干，每个像素和查询里的字符对齐，一个输出头直接给出匹配图和每处出现的四个角点。一个网络，一次前向，560 万参数。

- 从零训练，不用预训练权重；训练数据全部是在游戏录像上合成的文字，再过真实的 H.264 压缩
- 最终一轮训练 18 万步，训练数据 100% 合成，没有一帧人工标注
- 案例录像：检测→跟踪→边距整条流程把 280 个目标实例全部盖住 90% 以上，零漏检
- KSP 动画字幕：IoU 0.7 严格口径下 AP 0.999，OCR 基线 0.114；角点误差 0.089 倍字高
- 差一个字的变体照样命中：93.3%，OCR 基线 75.4%
- Mac mini M4 神经引擎（Core ML fp16）每帧 13.9–14.3 毫秒；OCR 流水线在 GPU 上约 150 毫秒
- 局限：只适用于屏幕上的界面文字和字幕，街景和文档文字召回只有 0.28–0.53

代码：https://github.com/StevenLi-phoenix/qts-query-text-spotting
权重：https://huggingface.co/Steven10429/qts-query-text-spotting

制作：策划与监制 Steven Li；模型设计、训练与评测 Claude Fable 5.2（Anthropic）+ Gemini（Google）；本片脚本、画面、配音、音乐 Claude Opus 5.5（Anthropic）。

素材：War Thunder 游戏录像（Gaijin Entertainment），违规玩家名在每一帧都已打码或模糊；KSP 视频《Can you Beat KSP Science Mode in 10 Kerbal Days ?》，作者 Kerbas（YouTube J6ZHrNRN6UQ）。旁白为 Microsoft Edge 神经网络语音，音乐与音效为程序合成。

**标签**：计算机视觉, 深度学习, OCR, 文字识别, 视频处理, 字幕翻译, Core ML, PyTorch

## English

**Title**: QTS: ask for a string, get every place it appears in a video | query-conditioned text spotting, trained from scratch

**Description**:

A game recording was sent back by platform moderation three times because of one banned player name on screen: 14 pixels tall, smeared by compression, overlapping other nameplates. Off-the-shelf OCR kept missing it.

QTS (Query-conditioned Text Spotting) asks the question directly instead of reading the whole frame. The query is rendered as glyphs and encoded once; the frame runs through a convolutional backbone; every pixel is aligned to a character of the query; one head outputs a match map and the four corners of every occurrence. One network, one pass, 5.6 million parameters.

- Trained from scratch, no pretrained weights, on synthetic text drawn over game footage and pushed through real H.264 compression
- Final run: 180,000 steps, 100 % synthetic training data, not one hand-labelled training frame
- Case recording: detection + tracking + margin cover all 280 hand-labelled target instances by at least 90 %, zero misses
- Animated KSP subtitles: AP 0.999 at IoU ≥ 0.7 against 0.114 for an OCR pipeline baseline; mean corner error 0.089 text heights
- One-edit variants of the target still hit: 93.3 % vs 75.4 % for the baseline
- 13.9–14.3 ms per frame on the Mac mini M4 Neural Engine (Core ML fp16); the OCR pipeline needs about 150 ms per frame on a GPU
- Limits: built for screen UI text and subtitles; on street scenes and documents recall is only 0.28–0.53

Code: https://github.com/StevenLi-phoenix/qts-query-text-spotting
Weights: https://huggingface.co/Steven10429/qts-query-text-spotting

Credits: concept and direction Steven Li; model design, training and evaluation Claude Fable 5.2 (Anthropic) + Gemini (Google); this film (script, graphics, narration, music) Claude Opus 5.5 (Anthropic).

Footage: War Thunder gameplay recording (Gaijin Entertainment), the banned name masked or blurred in every frame; KSP video "Can you Beat KSP Science Mode in 10 Kerbal Days ?" by Kerbas (YouTube J6ZHrNRN6UQ). Narration: Microsoft Edge neural TTS. Music and sound: synthesized for this video.

**Tags**: computer vision, deep learning, OCR, text spotting, video, subtitles, Core ML, PyTorch

## Résumé lines

English:

- Built QTS, a 5.6M-parameter query-conditioned text spotter trained from scratch on synthetic video, reaching 0.999 AP at IoU 0.7 on hand-labelled animated subtitles versus 0.114 for an OCR-pipeline baseline.
- Designed the synthetic data and evaluation pipeline (text over game footage, real H.264 degradation, hand-labelled real recordings, same-scorer OCR baseline); the final model trains on synthetic data only, with no pretrained weights.
- Deployed the model to the Apple Neural Engine via Core ML at 13.9–14.3 ms per 1280×736 frame (OCR baseline: ~150 ms/frame on GPU); the masking pipeline covered 280/280 target instances in a real recording with zero misses.
- Built a multi-query Core ML runtime for a Mac mini M4: a whole word list compiles into one graph (frame encoder once, every query head on the Neural Engine), 210 ms vs ~520 ms per frame on PyTorch MPS for 45 queries.

中文：

- 设计并从零训练查询式文字定位模型 QTS（560 万参数），在人工标注的动画字幕上 IoU 0.7 口径 AP 达 0.999，同口径 OCR 流水线基线为 0.114。
- 搭建合成数据与评测流程（游戏录像上叠字、真实 H.264 退化、人工标注真实录像、同一打分器的 OCR 基线），最终模型只用合成数据训练、不用预训练权重。
- 经 Core ML 部署到 Apple 神经引擎，1280×736 每帧 13.9–14.3 毫秒（OCR 基线 GPU 上约 150 毫秒）；打码流程在真实录像上盖住全部 280 个目标实例、零漏检。
- 为 Mac mini M4 做了多查询 Core ML 运行时：整份词表编成一张图（帧编码一次、所有查询头留在神经引擎上），45 个查询每帧 210 毫秒，PyTorch MPS 约 520 毫秒。
