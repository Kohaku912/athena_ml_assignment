"""Claims, capacity conversion and document-evidence consistency tests."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from ettpoc import config as C
from ettpoc.analysis import allowed_load_factor
from ettpoc import claims as CL


def test_allowed_load_factor_formula():
    assert allowed_load_factor(0.0, 50.0, 0.8) == pytest.approx(1.0)
    expected = ((50.0 - 10.0) / 50.0) ** (1.0 / 1.6)
    assert allowed_load_factor(10.0, 50.0, 0.8) == pytest.approx(expected)
    assert allowed_load_factor(60.0, 50.0, 0.8) == 0.0


def test_primary_claims_match_tables_and_holm():
    tab = C.TAB_DIR
    overall = pd.read_csv(tab / "results_overall.csv")
    pt = CL.primary_table(overall)
    prim = pt[pt.family == "primary"]
    assert len(prim) == 4
    assert set(prim["station"]) == {"ETTh1", "ETTh2"}
    assert set(prim["horizon_h"]) == {6, 24}
    assert (prim["DM_p_holm_family"] >= prim["DM_p"] - 1e-15).all()
    # skills vs strongest simple baseline must never exceed skills vs persistence when seasonal naive is stronger
    for _, r in prim.iterrows():
        assert r["skill_vs_best_simple"] <= r["skill_vs_persistence"] + 1e-12 or r["best_simple_model"] == "Persistence"


def test_key_claims_json_and_readme_are_consistent():
    tab = C.TAB_DIR
    kc = json.loads((tab / "key_claims.json").read_text(encoding="utf-8"))
    assert len(kc["primary_and_secondary"]) == 8
    assert len(kc["alerts_margin0"]) == 4
    assert "results_primary_ci.csv" in [p.name for p in tab.glob("results_primary_ci.csv")]
    assert len(kc.get("alerts_extra_margin0") or []) == 16
    assert len(kc.get("value_extra") or []) == 16
    overall = pd.read_csv(tab / "results_overall.csv")
    pt = CL.primary_table(overall)
    for _, r in pt[pt.family == "primary"].iterrows():
        match = [x for x in kc["primary_and_secondary"] if x["family"] == "primary" and x["station"] == r["station"] and x["horizon_h"] == r["horizon_h"]]
        assert len(match) == 1
        assert match[0]["MAE"] == pytest.approx(r["MAE"], rel=1e-9)
        assert match[0]["skill_vs_best_simple"] == pytest.approx(r["skill_vs_best_simple"], rel=1e-9)
    readme = (C.ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"<!-- RESULTS:START -->(.*?)<!-- RESULTS:END -->", readme, re.S)
    assert m is not None and len(m.group(1)) > 500
    block = m.group(1)
    for _, r in pt[pt.family == "primary"].iterrows():
        assert f"{r['MAE']:.3f}℃" in block
        assert f"{100 * r['skill_vs_best_simple']:+.1f}%" in block
    kc_ext = kc.get("extended_models") or []
    assert len(kc_ext) == 20
    assert {x["model"] for x in kc_ext} == {"MLP", "LSTM", "Transformer", "GreyBox", "Ensemble"}
    assert "拡張モデル比較" in block and "GreyBox" in block
    kc_extra = kc.get("extra_models") or []
    assert len(kc_extra) == 16
    assert {x["model"] for x in kc_extra} == {"DLinear", "NLinear", "LightGBM", "EnsembleV2"}
    assert "追加検証" in block and "LightGBM" in block and "DLinear" in block
    assert len(kc.get("advanced_models") or []) == 8
    assert {x["model"] for x in kc["advanced_models"]} == {"TSMixer", "PatchTST"}
    assert "TSMixer" in block and "PatchTST" in block
    assert len(kc.get("prob_alerts") or []) == 24
    assert "確率ベースアラート" in block and "q90" in block
    assert len(kc.get("cost_alerts") or []) == 10
    assert "コスト閾値" in block and "不採用" in block
    assert len(kc.get("anomaly") or []) == 20
    assert "異常検知" in block and "q99.8" in block


def test_pdf_evidence_exists_and_has_no_overflow():
    pdf = C.SLIDE_DIR / "ETT_PoC_Report.pdf"
    assert pdf.exists() and pdf.stat().st_size > 100_000
    import pymupdf

    doc = pymupdf.open(pdf)
    assert doc.page_count >= 20
    audit = pd.read_csv(C.TAB_DIR / "visual_audit.csv")
    assert len(audit) == doc.page_count and bool(audit["ok"].all())
    text = "\n".join(p.get_text() for p in doc)
    for need in ("最良単純予測", "Ridge(T)", "余裕幅0℃", "GreyBox", "Transformer", "異常検知", "LightGBM", "DLinear", "APPENDIX"):
        assert need in text
    for p in doc:
        blocks = p.get_text("blocks")
        for b in blocks:
            assert b[3] <= p.rect.height + 1.5
            assert b[2] <= p.rect.width + 1.5
        assert max(b[3] for b in blocks) <= 535
        for i in range(len(blocks)):
            for j in range(i + 1, len(blocks)):
                a, b = blocks[i], blocks[j]
                x0, y0 = max(a[0], b[0]), max(a[1], b[1])
                x1, y1 = min(a[2], b[2]), min(a[3], b[3])
                assert x1 - x0 <= 2 or y1 - y0 <= 2
    doc.close()
