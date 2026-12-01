"""Score a frozen v2 run on a later catalog period without refitting anything."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import HORIZON, build_daily, make_features, schema
from .evaluation import calibrated, paired_block_interval, reliability, scores
from .legacy import predict_legacy
from .train import predict, sha256, write_json


def evaluate_forward(
    run,
    new_catalog,
    start="2026-04-01",
    end_exclusive="2026-09-01",
    history=None,
    previously_inspected=False,
):
    run = Path(run)
    new_catalog = Path(new_catalog)
    if history is None:
        history = Path(json.loads((run / "manifest.json").read_text())["catalog_path"])
    output = run / "forward_2026"
    if output.exists():
        raise FileExistsError(output)
    source_manifest = json.loads((new_catalog.parent / "manifest.json").read_text())
    if source_manifest["status"] != "complete":
        raise ValueError("Additional catalog download is incomplete")
    if pd.Timestamp(source_manifest["end_exclusive"]) < pd.Timestamp(end_exclusive):
        raise ValueError("Incomplete target horizon coverage")
    additions = pd.read_csv(new_catalog, low_memory=False)
    previous = pd.read_csv(history, low_memory=False)
    history_source = (
        sorted(previous["source"].dropna().unique().tolist())
        if "source" in previous
        else ["Kandilli/local"]
    )
    boundary = pd.Timestamp(source_manifest["start"])
    previous = previous[pd.to_datetime(previous.date, format="mixed") < boundary]
    frame = pd.concat([previous, additions], ignore_index=True)
    daily = build_daily(frame, end_exclusive=end_exclusive)
    mask = (
        (daily["dates"] >= start)
        & (daily["dates"] + pd.Timedelta(days=HORIZON) <= end_exclusive)
        & daily["clean"]
    )
    if not mask.any():
        raise ValueError("No fully observed forward windows")
    output.mkdir(exist_ok=False)
    indices = np.flatnonzero(mask)
    dates = daily["dates"][mask]
    frozen = {task: sha256(run / f"{task}.joblib") for task in ["regional", "spatial"]}
    manifest = {
        "new_catalog_sha256": sha256(new_catalog),
        "history_sha256": sha256(history),
        "frozen_models_sha256": frozen,
        "start": str(dates[0].date()),
        "last_reference": str(dates[-1].date()),
        "reference_days": int(mask.sum()),
        "source": source_manifest,
        "protocol": "No fitting, calibration, threshold selection or model selection on 2026 data. All choices frozen before this evaluation.",
        "history_source": history_source,
        "previously_inspected": previously_inspected,
        "limitations": "Historical catalogs may be revised; this is a retrospective forward-date test, not predictions issued in real time. When previously_inspected=true, the period is a reused research diagnostic, not a virgin test.",
    }
    write_json(output / "manifest.json", manifest)
    results = {}
    with threadpool_limits(limits=2):
        for task in ["regional", "spatial"]:
            print(f"Forward evaluation {task}: {len(indices)} reference days", flush=True)
            bundle = joblib.load(run / f"{task}.joblib")
            if bundle["schema"] != schema():
                raise ValueError("Model schema differs from evaluator")
            x, names, rate, persistence = make_features(daily, task)
            if names != bundle["feature_names"]:
                raise ValueError("Feature schema mismatch")
            target = daily["y_" + task][mask]
            new = calibrated(predict(bundle["model"], x[mask]), bundle["calibrator"])
            old = predict_legacy(daily, indices, task, run / "legacy")
            prob = {
                "new": new,
                "new_unlimited_f1": new,
                "legacy": old,
                "legacy_retuned": old,
                "rate_baseline": rate[mask],
                "persistence": persistence[mask],
            }
            thresholds = {
                "new": bundle["threshold"],
                "new_unlimited_f1": bundle["unlimited_f1_threshold"],
                "legacy": 0.6 if task == "regional" else 0.4,
                "legacy_retuned": bundle["legacy_retuned_threshold"],
                "rate_baseline": bundle["rate_baseline_threshold"],
                "persistence": 0.5,
            }
            results[task] = {
                "metrics": {name: scores(target, p, thresholds[name]) for name, p in prob.items()},
                "paired_new_minus_legacy": paired_block_interval(
                    target, new, old, thresholds["new"], thresholds["legacy"]
                ),
                "paired_new_minus_legacy_retuned": paired_block_interval(
                    target, new, old, thresholds["new"], thresholds["legacy_retuned"]
                ),
                "reliability": {name: reliability(target, p) for name, p in prob.items()},
            }
            np.savez_compressed(
                output / f"{task}_predictions.npz", dates=dates.to_numpy(), target=target, **prob
            )
            write_json(output / "results.json", results)
            print(json.dumps(results[task]["metrics"], indent=2), flush=True)
            del x
    for task, digest in frozen.items():
        if sha256(run / f"{task}.joblib") != digest:
            raise RuntimeError("Model mutated during forward evaluation")
    lines = [
        "**2026: dondurulmuş yeni ve eski modellerin ek dönem karşılaştırması**",
        "",
        f"Tahmin referansları: {manifest['start']}–{manifest['last_reference']} ({len(indices)} gün); her hedef sonraki tam yedi gün. Bu dönemde eğitim, model seçimi, kalibrasyon veya eşik ayarı yapılmadı. Yeni modeller ve eşikler bu değerlendirmeden önce dosyaya sabitlendi.",
        "",
        f"Kaynak: AFAD'ın herkese açık kataloğu; 2026 Ocak–Ağustos aralıkları yanıt sınırına karşı bölünerek indirildi. Tahminler Nisan'da başlar; böylece 90 günlük yakın geçmiş aynı AFAD kaynağından gelir. Eğitim/geçmiş kaynağı: {history_source}. Eski ağırlıkların eğitimi Kandilli/local verisidir. Kaynak farkları ve sonradan katalog revizyonları sonuçları etkileyebilir. Bu, geçmiş tarihlerde gerçekten yayımlanmış tahminlerin testi değildir.",
        "",
        (
            "Bu 2026 dönemi önceki deneyde incelendi. Veri kaynağının değiştirilmesi o tanıdan sonra yapıldığı için bu sonuçlar yeniden kullanılan araştırma değerlendirmesidir; yeni, bağımsız bir başarı kanıtı değildir."
            if previously_inspected
            else "Bu ek dönemin sonuçları model veya eşik seçmek için kullanılmadı."
        ),
        "",
        "| Hedef | Yöntem | Precision | Recall | F1 | Average precision | Brier ↓ | Yanlış alarm | Alarm oranı |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task, r in results.items():
        for name, m in r["metrics"].items():
            lines.append(
                f"| {task} | {name} | %{m['precision']*100:.2f} | %{m['recall']*100:.2f} | {m['f1']:.4f} | {m['average_precision']:.4f} | {m['brier']:.5f} | {m['fp']} | %{m['alarm_fraction']*100:.2f} |"
            )
        lines += [
            "",
            f"{task}, yeni−eski F1 farkı %95 blok aralığı: {r['paired_new_minus_legacy']['f1_difference_95pct']}. Yeni−yeniden eşiklenmiş eski F1 farkı: {r['paired_new_minus_legacy_retuned']['f1_difference_95pct']}. Sıfırı içeren aralık üstünlük kanıtı değildir.",
            "",
        ]
    lines += [
        "Sayılar benzersiz deprem değil, örtüşen gün–pencere veya hücre–pencere sayılarıdır. Güven aralıkları 30 günlük eşleştirilmiş bloklarla hesaplanır. Kısa dönem ve az sayıda bağımsız büyük olay, sonuçların genellenmesini sınırlar.",
        "",
        "`manifest.json` indirilen kaynağı ve dondurulmuş model hashlerini; `results.json` metrikleri; `*_predictions.npz` tüm eşleşmiş tahminleri içerir.",
    ]
    (output / "comparison.md").write_text("\n".join(lines))
    return output
