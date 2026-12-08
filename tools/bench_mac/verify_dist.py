"""Check every package in dist/ against manifest.json without Core ML runtime (works on Linux):
re-open with skip_model_load=True, require an mlprogram with fp16 I/O and the manifest's input/output names and shapes.

    .venv-coreml/bin/python tools/bench_mac/verify_dist.py [dist_dir]
"""
import json
import sys
from pathlib import Path

import coremltools as ct

dist = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "dist"
man = json.loads((dist / "manifest.json").read_text())
bad = 0
for r in man["packages"]:
    if r["status"] != "ok":
        print("SKIP (not exported)", r["name"], r.get("error"))
        bad += 1
        continue
    try:
        spec = ct.models.MLModel(str(dist / r["file"]), skip_model_load=True).get_spec()
        assert spec.WhichOneof("Type") == "mlProgram", "not an mlprogram"
        f = lambda fs: [(x.name, list(x.type.multiArrayType.shape), x.type.multiArrayType.dataType) for x in fs]  # noqa: E731
        ins, outs = f(spec.description.input), f(spec.description.output)
        assert ins == [(i["name"], i["shape"], 65552) for i in r["inputs"]], f"inputs differ: {ins}"
        assert outs == [(o["name"], o["shape"], 65552) for o in r["outputs"]], f"outputs differ: {outs}"
        assert len(spec.mlProgram.functions["main"].block_specializations) >= 1
        print(f"ok   {r['name']:36s} in={[i[1] for i in ins]} out={[o[1] for o in outs]}")
    except Exception as e:
        bad += 1
        print(f"FAIL {r['name']}: {type(e).__name__}: {e}")
print("all packages pass" if not bad else f"{bad} problem(s)")
sys.exit(1 if bad else 0)
