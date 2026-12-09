"""Narration of the QTS promo, English and Simplified Chinese, one entry per spoken line.

`en` / `zh` is the subtitle text; `en_tts` / `zh_tts` (optional) is what the voice reads when the written form would
be mispronounced. Every number is listed with its source in SOURCES.md. The case recording's target string is
never written anywhere: it is "a banned player name" / 「一个违规的玩家名」.
"""
from typing import NamedTuple


class Line(NamedTuple):
    id: str
    en: str
    zh: str
    en_tts: str = ""
    zh_tts: str = ""

    def text(self, lang: str) -> str:
        return self.en if lang == "en" else self.zh

    def tts(self, lang: str) -> str:
        return (self.en_tts or self.en) if lang == "en" else (self.zh_tts or self.zh)


LINES: list[Line] = [
    # open: the hardest real shot
    Line("a1", "This game recording was sent back by platform moderation three times.",
         "这段游戏录像，被平台审核退回了三次。"),
    Line("a2", "The reason: a banned player name. Fourteen pixels tall, blurred by compression, overlapping other nameplates.",
         "原因是画面里一个违规的玩家名：只有 14 像素高，被压缩糊成一片，还和别的名牌叠在一起。"),
    Line("a3", "Off-the-shelf OCR kept missing it. So I built a model that asks one question, in every frame: where is this string?",
         "现成的 OCR 一次次漏掉它。于是我训练了一个模型，逐帧只回答一个问题：这串字在哪？"),
    # the problem
    Line("b1", "The usual fix is a pipeline: find all the text, read every line, then search.",
         "常规做法是一条流水线：找出所有文字，逐行识别，再搜索。"),
    Line("b2", "It reads everything to find one thing, at about 150 milliseconds a frame on a GPU.",
         "为了找一个名字，要把整个画面读一遍，在 GPU 上每帧约 150 毫秒。"),
    Line("b3", "Misread a blurry nameplate, and the search comes up empty. The name stays on screen.",
         "模糊的名牌一旦认错，搜索就落空，名字就留在了画面上。"),
    # the idea
    Line("c1", "QTS asks the question directly. The query is drawn as glyphs and encoded once.",
         "QTS 直接回答这个问题。查询串先渲染成字形，只编码一次。",
         zh_tts="Q T S 直接回答这个问题。查询串先渲染成字形，只编码一次。"),
    Line("c2", "The frame runs through a convolutional backbone, and each pixel is aligned to a character of the query.",
         "画面经过卷积主干网络，每个像素都和查询里的某个字符对齐。"),
    Line("c3", "One head outputs a match map and the four corners of each occurrence. One network, one pass, 5.6 million parameters.",
         "一个输出头给出匹配图和每处出现的四个角点。一个网络，一次前向，560 万参数。"),
    # data and training
    Line("d1", "There is no labelled data for this task, so the model trains from scratch, with no pretrained weights, on synthetic video.",
         "这个任务没有现成的标注数据，所以模型从零训练，不用预训练权重，数据全靠合成。"),
    Line("d2", "Text is drawn over game footage, then pushed through real H.264 compression, so every label is exact.",
         "文字叠加在游戏录像上，再过一遍真实的 H.264 压缩，每个标签都是精确的。",
         en_tts="Text is drawn over game footage, then pushed through real H 264 compression, so every label is exact.",
         zh_tts="文字叠加在游戏录像上，再过一遍真实的 H 264 压缩，每个标签都是精确的。"),
    Line("d3", "The final run: 180,000 steps, thirteen hours on one RTX 4070 Ti SUPER. Twenty-six hours from first commit to final weights.",
         "最终一轮训练 18 万步，在一张 RTX 4070 Ti SUPER 上跑了 13 小时；从第一个提交到最终权重，共 26 小时。",
         en_tts="The final run: 180,000 steps, thirteen hours on one RTX forty seventy Ti Super. Twenty-six hours from first commit to final weights.",
         zh_tts="最终一轮训练 18 万步，在一张 RTX 四零七零 Ti Super 显卡上跑了 13 小时；从第一个提交到最终权重，共 26 小时。"),
    # evaluation and masking
    Line("e1", "Evaluation runs on hand-labelled real recordings, with an OCR baseline scored by the same code.",
         "评测只用人工标注的真实录像，OCR 基线也用同一套代码打分。"),
    Line("e2", "On the case recording, detection, tracking and margin together cover all 280 target instances by at least 90 percent. Zero misses.",
         "在案例录像上，检测、跟踪加边距，把 280 个目标实例全部盖住 90% 以上，零漏检。",
         zh_tts="在案例录像上，检测、跟踪加边距，把 280 个目标实例全部盖住百分之 90 以上，零漏检。"),
    Line("e3", "Corner error stays under a tenth of the text height: 0.098 on the game, 0.089 on subtitles.",
         "角点误差不到字高的十分之一：游戏画面 0.098，字幕 0.089。"),
    # subtitle replacement and the baseline
    Line("f1", "Exact corners can carry text, too. This caption slides, shrinks and fades, and the translation follows it frame by frame.",
         "角点准，就能嵌字翻译。这条字幕滑入、缩小、淡出，译文逐帧跟着它走。"),
    Line("f2", "At a strict IoU of 0.7, QTS scores an AP of 0.999 on these subtitles. The OCR baseline: 0.114.",
         "在 IoU 0.7 的严格口径下，QTS 在这组字幕上的 AP 是 0.999，OCR 基线只有 0.114。",
         en_tts="At a strict I o U of 0.7, QTS scores an A P of 0.999 on these subtitles. The OCR baseline: 0.114.",
         zh_tts="在 I o U 0.7 的严格口径下，Q T S 在这组字幕上的 A P 是 0.999，OCR 基线方法只有 0.114。"),
    # fuzzy matching
    Line("g1", "Deliberate misspellings are covered, too. A query one edit away still hits 93.3 percent of variants, against 75.4 for the baseline.",
         "故意写错一个字也逃不掉：只差一处编辑的变体，命中率 93.3%，基线是 75.4%。",
         zh_tts="故意写错一个字也逃不掉：只差一处编辑的变体，命中率百分之 93.3，基线方法是百分之 75.4。"),
    # speed
    Line("h1", "On the Neural Engine of a Mac mini M4, the network runs in 13.9 to 14.3 milliseconds per frame. The OCR pipeline needs about 150.",
         "在 Mac mini M4 的神经引擎上，网络每帧只要 13.9 到 14.3 毫秒；OCR 流水线约 150 毫秒。"),
    # limits
    Line("i1", "It is built for screen text. On street scenes and documents, recall drops to 0.28 to 0.53.",
         "它专为屏幕文字设计；换成街景和文档，召回只有 0.28 到 0.53。"),
    # outro
    Line("j1", "Code and weights are open. QTS: ask for a string, get every place it appears.",
         "代码和权重均已开源。QTS：给一串字，找出它出现的每一处。",
         zh_tts="代码和权重均已开源。Q T S：给一串字，找出它出现的每一处。"),
]

BY_ID = {ln.id: ln for ln in LINES}
VOICE = {"en": ("en-US-ChristopherNeural", "+8%"), "zh": ("zh-CN-YunxiNeural", "+10%")}
