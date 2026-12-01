"""Offline interactive SVG research report; no map tiles or external JavaScript."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, inside, utc, write_json
from .data import asof_catalog
from .geometry import xy
from .predict import predict
from .prepare import load_prepared
from .state import gnss_state


def report(run, output=None):
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    prepared = Path(manifest["prepared"])
    meta = json.loads((prepared / "manifest.json").read_text())
    forecasts = sorted((run / "forecasts").glob("*.json")) if (run / "forecasts").exists() else []
    if not forecasts:
        forecasts = [predict(run, meta["coverage_end_exclusive"], simulations=4096)]
    forecast = json.loads(forecasts[-1].read_text())
    prepared = Path(forecast.get("prepared", prepared))
    revisions, gnss, geometry, meta = load_prepared(prepared)
    t = utc(forecast["asof"])
    events = asof_catalog(revisions, t, forecast["mode"])
    e = events[inside(events) & events.time.ge(t - pd.Timedelta(days=365))]
    weights = geometry.weights(xy(e.longitude, e.latitude))
    series = {}
    dates = pd.date_range(t - pd.Timedelta(days=365), t, freq="7D")
    for i, sid in enumerate(geometry.ids):
        series[sid] = [
            {
                "date": str(d.date()),
                "count30": float(
                    weights[(e.time < d) & (e.time >= d - pd.Timedelta(days=30)), i].sum()
                ),
            }
            for d in dates
        ]
    station_series = {}
    station_options = {}
    observations = gnss_state(gnss, t, forecast["mode"])
    for i, sid in enumerate(geometry.ids):
        near = [
            {
                **s,
                "distance_km": float(
                    np.linalg.norm(xy([s["longitude"]], [s["latitude"]])[0] - geometry.centers[i])
                ),
            }
            for s in observations
        ]
        station_options[sid] = sorted(
            [s for s in near if s["distance_km"] <= 100],
            key=lambda s: (not s["available"], s["age_days"], s["distance_km"]),
        )
    available = gnss.time.lt(t) & gnss.time.ge(t - pd.Timedelta(days=365))
    available &= (
        gnss.received_at.le(t)
        if forecast["mode"] == "prospective"
        else gnss.time.le(t - pd.Timedelta(days=14))
    )
    for site, g in gnss[available].groupby("site"):
        g = g.sort_values("time").iloc[::7]
        station_series[site] = [
            {
                "date": str(r.time.date()),
                "east": float(r.east_mm - g.east_mm.iloc[0]),
                "north": float(r.north_mm - g.north_mm.iloc[0]),
            }
            for _, r in g.iterrows()
        ]
    legacy_path = ROOT / "reports/model_upgrade_2026-09-06/promotion_decision.json"
    bundle = {
        "forecast": forecast,
        "results": json.loads((run / "results.json").read_text()),
        "manifest": manifest,
        "quality": meta,
        "parent_fault_literature": geometry.properties,
        "sections": json.loads((prepared / "sections.geojson").read_text()),
        "ipgp": json.loads((prepared / "ipgp.geojson").read_text()),
        "series": series,
        "gnss_series": station_series,
        "station_options": station_options,
        "events": e[["longitude", "latitude", "magnitude"]].to_dict("records"),
        "legacy": json.loads(legacy_path.read_text()),
        "diagnostics": (
            json.loads((run / "diagnostics.json").read_text())
            if (run / "diagnostics.json").exists()
            else {}
        ),
        "robustness": (
            json.loads((run / "robustness.json").read_text())
            if (run / "robustness.json").exists()
            else {"status": "pending"}
        ),
    }
    out = Path(output or run / "report")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "report_data.json", bundle)
    data = json.dumps(bundle, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    template = (Path(__file__).parent / "panel.html").read_text()
    (out / "index.html").write_text(template.replace("__REPORT_DATA__", data))
    r = bundle["results"]
    lines = [
        "# Marmara fay davranışı — v3 araştırma raporu",
        "",
        r["promotion"]["verdict"],
        "",
        f"Veri kesimi: {forecast['asof']}. Kayıt türü: {forecast['mode']}; canlı deprem uyarısı değildir.",
        f"Korunan eski modeller: `models/fault_v3/legacy_archive`. Yeni ana aday: {r['selected_candidate']}.",
        "",
        "| Ufuk | Model | Brier ↓ | Log loss ↓ | Pozitif pencere |",
        "|---|---|---:|---:|---:|",
    ]
    for h, models in r["metrics"].items():
        for name, s in models.items():
            lines.append(
                f"| {h} gün | {name} | {s['brier']:.6f} | {s['log_loss']:.6f} | {s['positive_windows']} |"
            )
    lines += [
        "",
        "## Sınırlar",
        "",
        "- Faylı ETAS, fiziksel gerilim veya kırılmaya kalan süre modeli değildir.",
        "- GNSS geçmiş serileri yeniden işlenmiş ürünlerdir; varsayılan 14 günlük gecikme gerçek tarihsel erişimi kanıtlamaz.",
        "- Büyüklük türleri karışıktır. Ana hedef AFAD tarafından raporlanan M≥4 değeridir.",
        "- ETAS uzantısında geometri, sabitlenmiş tetiklenme parametrelerinin ardından eğitim sorumluluklarıyla öğrenilir; ortak tam yeniden uyarlama değildir.",
        "- Olasılık kalibrasyonu bölgesel ikili olaya uygulanır; olay sayısı ve parça olasılıkları ortak benzetimin ham çıktılarıdır.",
        "- EM yakınsaması, katalog tamlığı ve benzetim belirsizliği ilgili fit/robustness dosyalarında raporlanır.",
        "",
        "## Tekrar üretme",
        "",
        f"`.venv/bin/python main.py report-v3 --run {run}`",
        "",
        "[ETAS kaynak kodu](https://github.com/lmizrahi/etas) · [EFSM20](https://seismofaults.eu/efsm20data) · [IPGP](https://www.ipgp.fr/~delorme/marmara.php) · [GFZ](https://doi.org/10.5880/GFZ.4.2.2023.002) · [GNSS](https://geodesy.unr.edu/PlugNPlayPortal.php)",
    ]
    (out / "report.md").write_text("\n".join(lines))
    return out / "index.html"
