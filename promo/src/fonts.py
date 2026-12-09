"""Static font instances for the renderer.

Skia's FreeType backend here ignores variation coordinates, so the variable Inter / JetBrains Mono files are cut
into static instances with fontTools once: python src/fonts.py work/fonts
Input (same directory): Inter[opsz,wght].ttf, JetBrainsMono[wght].ttf (both SIL OFL, from Google Fonts);
Noto Sans CJK SC otf files are used as they are.
"""
import sys
from pathlib import Path

from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

d = Path(sys.argv[1])
jobs = [("Inter[opsz,wght].ttf", f"Inter-{w}{'D' if o == 32 else ''}.ttf", {"wght": w, "opsz": o})
        for w in (400, 500, 600, 700, 800) for o in (14, 32)]
jobs += [("JetBrainsMono[wght].ttf", f"JetBrainsMono-{w}.ttf", {"wght": w}) for w in (400, 500, 700)]
for src, dst, loc in jobs:
    out = d / dst
    if out.exists(): continue
    f = instancer.instantiateVariableFont(TTFont(str(d / src)), loc)
    f.save(str(out)); print("wrote", out)
