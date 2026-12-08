"""Independent evaluation of query-conditioned text spotting.

Every detector (the end-to-end model, the OCR-pipeline baseline, the legacy OCR + template-tracking detector) is turned
into the same prediction JSONL (see ``qts.io``) and scored by the same code (``qts.eval.metrics``).

Command line (``python -m qts.eval <command> --help``)::

    python -m qts.eval score --eval data/eval/case_p2 --pred preds/model.jsonl --out reports/model.json \\
        --name model --group-by meta:window --group-by height --group-by kind
    python -m qts.eval compare reports/*.json --op best_f1 --slice meta:window --metric recall --neg-kinds
    python -m qts.eval ocr-baseline --eval data/eval/case_p2 --config x2 --out preds/ocr_x2.jsonl   # orig | x2 | tiles
    python -m qts.eval convert-old --eval data/eval/case_p2 --source boxes_v3 --out preds/old.jsonl
    python -m qts.eval add-negatives --eval data/eval/case_p2 --out data/eval/case_p2_neg   # then score on the new root

Modules: ``geometry`` (general-quad IoU / area), ``cases`` (matching), ``table`` (vectorised view), ``metrics``
(scorer + report), ``tracking`` (IDF1, jitter), ``report`` (tables, comparison), ``baseline_ocr`` / ``ocr_worker``
(OCR pipeline, the worker runs in ``.venv-ocr``), ``convert_old`` (legacy results), ``negatives`` (negative queries).
"""
