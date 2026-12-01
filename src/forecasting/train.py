"""Train the v2 classifier baselines and compare them with the legacy models."""

import hashlib
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ..config import BASE_DIR, MASTER_DATASET_PATH, MODELS_DIR
from .data import GRID, build_daily, make_features, schema, split_masks
from .evaluation import (
    calibrate_fit,
    calibrated,
    choose_threshold,
    paired_block_interval,
    reliability,
    scores,
)
from .legacy import predict_legacy

SEED = 42
ALARM_BUDGETS = {"regional": 0.20, "spatial": 0.005}
CANDIDATES = {
    "logistic": {},
    "hgb_small": {
        "max_leaf_nodes": 7,
        "max_iter": 100,
        "learning_rate": 0.07,
        "l2_regularization": 10.0,
    },
    "hgb_medium": {
        "max_leaf_nodes": 15,
        "max_iter": 160,
        "learning_rate": 0.05,
        "l2_regularization": 30.0,
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def fit_candidate(name, x, y, task):
    x, y = x.reshape(-1, x.shape[-1]), y.ravel()
    if np.unique(y).size != 2:
        raise ValueError("Training block must contain both classes")
    weights = np.ones(len(y), float)
    # Keep every positive; importance-weight a deterministic sample of negatives.
    if task == "spatial":
        positives = np.flatnonzero(y == 1)
        negatives = np.flatnonzero(y == 0)
        count = min(180000, len(negatives))
        sampled = np.random.default_rng(SEED).choice(negatives, size=count, replace=False)
        ix = np.concatenate([positives, sampled])
        weights = np.concatenate([np.ones(len(positives)), np.full(count, len(negatives) / count)])
        weights /= weights.mean()
        x, y = x[ix], y[ix]
    if name == "logistic":
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=500, random_state=SEED)
        )
        model.fit(x, y, logisticregression__sample_weight=weights)
    else:
        model = HistGradientBoostingClassifier(
            **CANDIDATES[name],
            early_stopping=False,
            min_samples_leaf=50 if task == "regional" else 100,
            random_state=SEED,
        )
        model.fit(x, y, sample_weight=weights)
    return model


def predict(model, x):
    flat = x.reshape(-1, x.shape[-1])
    return np.concatenate(
        [model.predict_proba(flat[i : i + 50000])[:, 1] for i in range(0, len(flat), 50000)]
    ).reshape(x.shape[:-1])


def make_report(run, manifest, results):
    lines = [
        "**SENS — yeni model ve korunmuş eski modellerin karşılaştırması**",
        "",
        "Yeni modeller kronolojik bir deneyle eğitildi. Aday, kalibrasyon ve sayısal eşikler 2024 öncesinden seçildi. İlk denemenin 2024–2025 sonuçlarında aşırı alarm yükü görüldükten sonra alarm bütçesi politikası eklendi; bu yüzden 2024–2025 karşılaştırması geliştirme tanısıdır, tamamen dokunulmamış test iddiası taşımaz. Bağımsız 2026 ölçümü varsa ayrı raporlanır. Eski ağırlıklar 2024–2025 yıllarını eğitim/model seçimi sırasında görmüş olabilir. İki sürüm aynı tarihler, aynı hedef günler ve aynı coğrafi alan üzerinde ölçülür.",
        "",
        "Eski modelin girdisi doğru tarih ve coğrafyayla hazırlanır; eski canlı uygulamanın hatalı dar grid dönüşümü tekrarlanmaz. Bu, eski ağırlıkların korunarak ortak bir sözleşmeye uyarlanmış karşılaştırmasıdır. Önceki denetim sonuçları ayrı klasörde korunmuştur.",
        "",
        "**Deney düzeni**",
        "",
        "Aday eğitimi: 2004–2014; aday seçimi: 2015–2017. Kazanan, 2022 sonuna kadar geçerli eğitim pencerelerinde yeniden eğitildi. Olasılık dönüşümü: 2023 Ocak–Eylül; dönüşüm seçimi ve alarm eşiği: 2023 Ekim–Aralık; son test: 2024–2025. Her sınırda hedeflerin sonraki döneme taşmasını engelleyen altı referans günlük boşluk var. Girdiler yalnızca referans öncesindeki olayları içerir.",
        "",
        "Varsayılan alarm bütçesi, 2023 eşik döneminde bölgesel günlerin en çok %20'si ve hücre–pencerelerin en çok %0,5'i. Bu bütçe içinde F1'i en yüksek yapan eşik kullanılır. Gelecekte aynı alarm oranı garanti edilmez. Sınırsız F1 eşiği ve eski modelin aynı bütçeyle yeniden ayarlanmış eşiği de raporda karşılaştırma olarak korunur.",
        "",
        "Aylık <25 kayıt veya <7 aktif gün içeren dönemlere değen 90 günlük girdi / 7 günlük hedef pencereleri çıkarıldı. Bu, eksik katalog şüphesine yönelik sabit bir sezgiseldir; gerçek katalog tamlığını doğrulamaz ve örnek seçimini etkileyebilir. Katalog 2025 sonunda biter; deney 2026 canlı doğrulaması içermez. Yeni arayüz güncel veri olmadan bugüne ait tahmin üretmez.",
        "",
        f"Bölgesel hedef: 39–42° N / 25–31,5° E içinde M≥4. Mekânsal hedef: 39–42° N / 26–31,4° E içinde 0,2° hücrede M≥3,5 ({GRID.shape[0]}×{GRID.shape[1]}). Kaynak kapsamı dışında kalan doğu hücreleri değerlendirilmez.",
        "",
        "**Son test sonuçları**",
        "",
        "| Hedef | Yöntem | Precision | Recall | F1 | Average precision | Brier ↓ | Yanlış alarm |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, result in results.items():
        for label, m in result["test"].items():
            lines.append(
                f"| {task} | {label} | %{m['precision']*100:.2f} | %{m['recall']*100:.2f} | {m['f1']:.4f} | {m['average_precision']:.4f} | {m['brier']:.5f} | {m['fp']} |"
            )
    lines += [
        "",
        "Sayılar bölgesel gün–pencere veya hücre–pencere birimindedir; benzersiz deprem sayıları değildir. Aynı deprem ardışık hedeflerde tekrarlanabilir. Precision alarmların doğruluğunu, recall pozitif pencereleri yakalamayı, Brier olasılık hatasını ölçer. Basit geçmiş modeli, son hareketlilikten Poisson yaklaşımıyla skor hesaplar; ‘persistence’ son yedi günde aynı hedefin yaşanmasını tekrar eder.",
        "",
    ]
    for task, result in results.items():
        lines += [
            f"**{task}: seçim ve belirsizlik**",
            "",
            f"Seçilen aday: `{result['selected_candidate']}`. Olasılık dönüşümü: `{result['calibration']}`. 2023 döneminden seçilen eşik: {result['threshold']:.6f}.",
            "",
            f"Yeni − eski F1 farkının 30 günlük eşleştirilmiş blok bootstrap %95 aralığı: {result['paired_new_minus_legacy']['f1_difference_95pct']}. Brier farkının aralığı: {result['paired_new_minus_legacy']['brier_difference_95pct']}. F1 için pozitif, Brier için negatif fark yeni yöntemin lehinedir. Aralık sıfırı içeriyorsa üstünlük iddiası desteklenmez.",
            "",
        ]
    lines += [
        "**Dosyalar ve tekrar çalıştırma**",
        "",
        "`manifest.json`: veri/eski ağırlık SHA-256 değerleri, kaynak kod arşivi, sürümler, kronolojik bloklar ve ön işleme sözleşmesi. `legacy/`: eski modellerin byte düzeyinde kopyaları. `regional.joblib`, `spatial.joblib`: yeni model + kalibrasyon + eşik + özellik şeması. `results.json`: seçim/test/yıllık metrikler ve güven aralıkları. `*_predictions.npz`: aynı örneklerde hedef ve tüm skorlar. `monthly_quality.csv`: veri kapsamı şüpheleri.",
        "",
        "```sh",
        ".venv/bin/python main.py train-v2",
        f".venv/bin/python main.py predict-v2 --run {run} --date 2026-01-01 --complete-through 2026-01-01",
        ".venv/bin/python -m unittest discover -s tests -v",
        "```",
        "",
        "`--complete-through` kataloğun hangi tarihe kadar tam gözlem içerdiğine dair açık kullanıcı beyanıdır (hariç üst sınır); bu sınır dışında tahmin reddedilir. Bilimsel olarak doğrulanmış deprem olasılığı iddiası yapılmaz. Ekrandaki çıktılar deneysel model skorlarıdır.",
        "",
        "Yöntem kaynakları: [scikit-learn zaman serisi doğrulaması](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html), [histogram gradient boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html), [olasılık kalibrasyonu](https://scikit-learn.org/stable/modules/calibration.html).",
    ]
    (run / "comparison.md").write_text("\n".join(lines))


def train_experiment(catalog=MASTER_DATASET_PATH, output=None):
    run = (
        Path(output)
        if output
        else MODELS_DIR / "experiments" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    existed = run.exists()
    with threadpool_limits(limits=2):
        try:
            return _train(Path(catalog), run)
        except Exception as exc:
            if not existed and (run / "manifest.json").exists():
                manifest = json.loads((run / "manifest.json").read_text())
                manifest.update(status="failed", error=str(exc))
                write_json(run / "manifest.json", manifest)
            raise


def _train(catalog, output):
    run = (
        Path(output)
        if output
        else MODELS_DIR / "experiments" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    run.mkdir(parents=True, exist_ok=False)
    snapshot = run / "legacy"
    snapshot.mkdir()
    hashes = {p.name: sha256(p) for p in MODELS_DIR.iterdir() if p.is_file()}
    for name in hashes:
        shutil.copy2(MODELS_DIR / name, snapshot / name)
    source_files = [
        BASE_DIR / "main.py",
        BASE_DIR / "requirements.txt",
        *sorted((BASE_DIR / "src").rglob("*.py")),
    ]
    with zipfile.ZipFile(run / "source.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in source_files:
            z.write(p, p.relative_to(BASE_DIR))
    manifest = {
        "status": "running",
        "schema": schema(),
        "catalog_path": str(catalog.resolve()),
        "catalog_sha256": sha256(catalog),
        "legacy_sha256": hashes,
        "seed": SEED,
        "candidates": CANDIDATES,
        "selection_metric": "validation average_precision; test never selects",
        "versions": {
            "python": sys.version,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "platform": platform.platform(),
        },
        "source_sha256": {str(p.relative_to(BASE_DIR)): sha256(p) for p in source_files},
        "negative_sampling": "All positives + at most 180000 negatives, inverse sampling weights; training only",
        "alarm_budgets": ALARM_BUDGETS,
        "development_note": "Alarm-budget policy added after initial 2024–2025 diagnostic. These years are not a virgin holdout. Freeze before separate 2026 evaluation.",
        "legacy_limit": "2024–2025 may have been used by old checkpoints; retrospective comparison only",
    }
    write_json(run / "manifest.json", manifest)
    (run / "environment.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    )
    print(f"Experiment directory: {run}", flush=True)
    daily = build_daily(pd.read_csv(catalog, low_memory=False))
    masks = split_masks(daily["dates"], daily["clean"])
    daily["monthly_quality"].to_csv(run / "monthly_quality.csv", index=False)
    manifest["blocks"] = {
        name: {
            "start": str(daily["dates"][mask][0].date()),
            "last_reference": str(daily["dates"][mask][-1].date()),
            "reference_days": int(mask.sum()),
        }
        for name, mask in masks.items()
    }
    write_json(run / "manifest.json", manifest)
    results = {}
    for task in ["regional", "spatial"]:
        print(f"Building {task} causal features...", flush=True)
        x, names, rate, persistence = make_features(daily, task)
        y = daily["y_" + task]
        trials = []
        for name in CANDIDATES:
            print(f"  Fitting {task}/{name} (no test access)", flush=True)
            model = fit_candidate(name, x[masks["train"]], y[masks["train"]], task)
            p = predict(model, x[masks["validation"]])
            trials.append(
                {
                    "candidate": name,
                    "average_precision": float(
                        average_precision_score(y[masks["validation"]].ravel(), p.ravel())
                    ),
                    "brier": float(brier_score_loss(y[masks["validation"]].ravel(), p.ravel())),
                }
            )
            print(f"  Validation: {trials[-1]}", flush=True)
        selected = max(trials, key=lambda row: (row["average_precision"], -row["brier"]))[
            "candidate"
        ]
        print(f"  Refit selected {selected} through 2022 (screened windows)", flush=True)
        model = fit_candidate(selected, x[masks["refit"]], y[masks["refit"]], task)
        raw_cal = predict(model, x[masks["calibration"]])
        calibrator = calibrate_fit(y[masks["calibration"]], raw_cal)
        raw_thr = predict(model, x[masks["threshold"]])
        fitted_thr = calibrated(raw_thr, calibrator)
        raw_error = brier_score_loss(y[masks["threshold"]].ravel(), raw_thr.ravel())
        fitted_error = brier_score_loss(y[masks["threshold"]].ravel(), fitted_thr.ravel())
        calibration_name = (
            "sigmoid" if fitted_error < raw_error and calibrator.coef_[0, 0] > 0 else "identity"
        )
        if calibration_name == "identity":
            calibrator = None
        threshold = choose_threshold(
            y[masks["threshold"]], calibrated(raw_thr, calibrator), ALARM_BUDGETS[task]
        )
        unlimited_threshold = choose_threshold(
            y[masks["threshold"]], calibrated(raw_thr, calibrator)
        )
        legacy_validation = predict_legacy(
            daily, np.flatnonzero(masks["threshold"]), task, snapshot
        )
        legacy_retuned = choose_threshold(
            y[masks["threshold"]], legacy_validation, ALARM_BUDGETS[task]
        )
        bundle = {
            "model": model,
            "calibrator": calibrator,
            "threshold": threshold,
            "task": task,
            "feature_names": names,
            "schema": schema(),
            "catalog_sha256": manifest["catalog_sha256"],
            "trained_before": "2023-01-01",
            "selected_before": "2024-01-01",
            "alarm_budget": ALARM_BUDGETS[task],
            "unlimited_f1_threshold": unlimited_threshold,
            "legacy_retuned_threshold": legacy_retuned,
        }
        # Freeze all choices on disk before predicting final test samples.
        joblib.dump(bundle, run / f"{task}.joblib", compress=3)
        print(
            f"  Frozen {task}: {selected}, {calibration_name}, threshold={threshold:.5f}. Evaluating test...",
            flush=True,
        )
        test = masks["test"]
        target = y[test]
        idx = np.flatnonzero(test)
        p_new = calibrated(predict(model, x[test]), calibrator)
        old = predict_legacy(daily, idx, task, snapshot)
        base_threshold = choose_threshold(
            y[masks["threshold"]], rate[masks["threshold"]], ALARM_BUDGETS[task]
        )
        bundle["rate_baseline_threshold"] = base_threshold
        joblib.dump(bundle, run / f"{task}.joblib", compress=3)
        old_threshold = 0.6 if task == "regional" else 0.4
        probabilities = {
            "new": p_new,
            "new_unlimited_f1": p_new,
            "legacy": old,
            "legacy_retuned": old,
            "rate_baseline": rate[test],
            "persistence": persistence[test],
            "constant": np.full(target.shape, float(y[masks["refit"]].mean())),
        }
        thresholds = {
            "new": threshold,
            "new_unlimited_f1": unlimited_threshold,
            "legacy": old_threshold,
            "legacy_retuned": legacy_retuned,
            "rate_baseline": base_threshold,
            "persistence": 0.5,
            "constant": 1.0,
        }
        entry = {
            "selected_candidate": selected,
            "trials": trials,
            "calibration": calibration_name,
            "calibration_selection_brier": {
                "identity": float(raw_error),
                "sigmoid": float(fitted_error),
            },
            "threshold": threshold,
            "thresholds": thresholds,
            "block_positives": {key: int(y[mask].sum()) for key, mask in masks.items()},
            "test": {key: scores(target, p, thresholds[key]) for key, p in probabilities.items()},
            "reliability": {key: reliability(target, p) for key, p in probabilities.items()},
            "yearly": {
                str(year): {
                    key: scores(
                        target[daily["dates"][test].year == year],
                        p[daily["dates"][test].year == year],
                        thresholds[key],
                    )
                    for key, p in probabilities.items()
                }
                for year in sorted(set(daily["dates"][test].year))
            },
            "paired_new_minus_legacy": paired_block_interval(
                target, p_new, old, threshold, old_threshold
            ),
            "paired_new_minus_legacy_retuned": paired_block_interval(
                target, p_new, old, threshold, legacy_retuned
            ),
            "paired_new_minus_rate_baseline": paired_block_interval(
                target, p_new, rate[test], threshold, base_threshold
            ),
        }
        np.savez_compressed(
            run / f"{task}_predictions.npz",
            dates=daily["dates"][test].to_numpy(),
            target=target,
            **probabilities,
        )
        results[task] = entry
        write_json(run / "results.json", results)
        print(json.dumps(entry["test"], indent=2), flush=True)
        del x, model
    for name, digest in hashes.items():
        if sha256(MODELS_DIR / name) != digest or sha256(snapshot / name) != digest:
            raise RuntimeError(f"Legacy artifact changed unexpectedly: {name}")
    manifest["status"] = "complete"
    manifest["legacy_unchanged"] = True
    manifest["artifacts_sha256"] = {p.name: sha256(p) for p in run.glob("*.joblib")}
    write_json(run / "manifest.json", manifest)
    make_report(run, manifest, results)
    print(f"COMPLETE: {run / 'comparison.md'}", flush=True)
    return run
