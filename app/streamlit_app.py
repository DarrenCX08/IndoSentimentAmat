"""Demo Streamlit: analisis sentimen review Bahasa Indonesia (baseline vs IndoBERT).

Memanggil API FastAPI (env SENTIMENT_API_URL, default http://localhost:8000). Jika API tidak
bisa dihubungi, model dimuat langsung di proses ini — jadi app juga bisa jalan sendiri
(mis. di Hugging Face Spaces). Kalau model IndoBERT tidak tersedia, app tetap jalan dengan
baseline saja.

Jalankan dari root proyek:
    .venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
"""
import html
import io
import json
import os
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import MAX_BATCH, MAX_TEXT_CHARS  # noqa: E402

# Kosongkan (SENTIMENT_API_URL="") untuk selalu memakai model lokal, mis. di Hugging Face Spaces.
API_URL = os.getenv("SENTIMENT_API_URL", "http://localhost:8000").rstrip("/")
REPORTS = ROOT / "reports"
LABELS = ["negative", "neutral", "positive"]
LABEL_ID = {"negative": "Negatif", "neutral": "Netral", "positive": "Positif"}
MODEL_NAMES = {"baseline": "TF-IDF + LogReg", "indobert": "IndoBERT"}
# Warna kategorikal tetap per model (slot 1 & 2 palet referensi) — tidak pernah berganti.
MODEL_COLORS = {"TF-IDF + LogReg": "#2a78d6", "IndoBERT": "#eb6834"}
# Tema Medali: satu koin per kelas.
MEDAL = {"negative": "#E0342F", "neutral": "#F2C230", "positive": "#3FB54A"}
MODEL_FILL = {"baseline": "#2a78d6", "indobert": "#eb6834"}
# Confusion matrix: warna model yang sama dalam bentuk RGB, plus warna angka di sel yang pekat
# (putih di biru, gelap di oranye) supaya kontrasnya cukup di tema gelap maupun terang.
MODEL_RGB = {"baseline": "42,120,214", "indobert": "235,104,52"}
MODEL_STRONG_TEXT = {"baseline": "#FFFFFF", "indobert": "#0B0B0F"}
MAX_ROWS = 1000  # batas jumlah review per batch di demo
EXAMPLES = [
    "pengirimannya cepat, packing rapi, barang original. mantap!",
    "barangnya sesuai deskripsi",
    "toko ini buka jam 9 pagi sampai jam 9 malam.",
    "aplikasinya sering error dan lemot, tolong diperbaiki",
    "wah hebat banget, pesanan saya hilang dua kali",
]

st.set_page_config(page_title="Sentimen Review Indonesia", page_icon=":material/toll:", layout="wide")


# ---------- Backend: API dengan fallback model lokal ----------
@st.cache_data(ttl=30, show_spinner=False)
def api_models() -> list[str]:
    """Model yang dimuat API, atau [] kalau API tidak bisa dipakai (minimal butuh baseline)."""
    if not API_URL:
        return []
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        loaded = r.json().get("models_loaded", []) if r.ok else []
    except (requests.RequestException, ValueError):
        return []
    return [m for m in MODEL_NAMES if m in loaded] if "baseline" in loaded else []


INDOBERT_RETRY_S = 60  # jeda sebelum mencoba memuat ulang IndoBERT setelah gagal


@st.cache_resource(show_spinner="Memuat model baseline…")
def _baseline_model():
    from src import baseline

    return baseline.load_model()


@st.cache_resource(show_spinner="Memuat model IndoBERT…")
def _indobert_model():
    # Exception tidak di-cache oleh st.cache_resource, jadi kegagalan (mis. HF Hub sedang
    # gangguan) akan dicoba lagi; hanya model yang berhasil dimuat yang disimpan.
    from src.indobert import IndoBertSentiment

    return IndoBertSentiment()


@st.cache_resource
def _indobert_failure() -> dict:
    """Status gagal terakhir, dibagi antar session: {"at": monotonic, "reason": str} atau {}."""
    return {}


def local_models() -> tuple[dict, str | None]:
    """-> (model yang berhasil dimuat, alasan IndoBERT tidak tersedia atau None)."""
    from src.indobert import MODEL_SOURCE, model_configured

    models = {"baseline": _baseline_model()}
    if not model_configured():
        return models, f"model tidak ditemukan di `{MODEL_SOURCE}`"
    failure = _indobert_failure()
    if failure and time.monotonic() - failure["at"] < INDOBERT_RETRY_S:
        return models, failure["reason"]  # jangan coba ulang tiap rerun selama masa jeda
    try:
        models["indobert"] = _indobert_model()
    except Exception as e:  # noqa: BLE001 — app tetap jalan dengan baseline
        failure.update(at=time.monotonic(),
                       reason=f"gagal dimuat dari `{MODEL_SOURCE}` ({type(e).__name__})")
        return models, failure["reason"]
    failure.clear()
    return models, None


def available_models() -> list[str]:
    return api_models() or [m for m in MODEL_NAMES if m in local_models()[0]]


def _predict_api(chunk: list[str]) -> dict[str, dict]:
    r = requests.post(f"{API_URL}/predict/batch", json={"texts": chunk, "model": "both"}, timeout=60)
    r.raise_for_status()
    return {o["model"]: o for o in r.json()["results"]}


def _predict_local(chunk: list[str]) -> dict[str, dict]:
    from src import baseline

    results = {}
    for name, model in local_models()[0].items():
        start = time.perf_counter()
        preds = baseline.predict(model, chunk) if name == "baseline" else model.predict(chunk)
        results[name] = {"predictions": preds, "latency_ms": (time.perf_counter() - start) * 1000}
    return results


def _predict_chunks(texts: list[str], fn) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(0, len(texts), MAX_BATCH):
        for name, r in fn(texts[i:i + MAX_BATCH]).items():
            o = out.setdefault(name, {"predictions": [], "latency_ms": 0.0})
            o["predictions"] += r["predictions"]
            o["latency_ms"] += r["latency_ms"]
    return {m: out[m] for m in MODEL_NAMES if m in out}  # urutan tetap: baseline, indobert


def predict(texts: list[str]) -> dict[str, dict]:
    """-> {model: {"predictions": [...], "latency_ms": float}} untuk tiap model yang tersedia."""
    if api_models():
        try:
            return _predict_chunks(texts, _predict_api)
        except (requests.RequestException, ValueError, KeyError) as e:
            api_models.clear()  # cek ulang /health di rerun berikutnya
            st.toast(f"API gagal ({type(e).__name__}), beralih ke model lokal.", icon=":material/warning:")
    return _predict_chunks(texts, _predict_local)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    files = {"baseline": "baseline_metrics.json", "indobert": "indobert_metrics.json"}
    return {m: json.loads((REPORTS / f).read_text(encoding="utf-8")) for m, f in files.items()
            if (REPORTS / f).exists()}


def read_csv_upload(upload) -> pd.DataFrame:
    """Baca CSV unggahan: UTF-8 (dengan/tanpa BOM) atau cp1252, pemisah `,` atau `;` (Excel lokal ID)."""
    raw = upload.getvalue()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw.decode("cp1252", errors="replace")
    # Pemisah ditentukan dari baris header SEBELUM parsing: kalau dicoba `,` dulu, file `;` yang
    # isi review-nya mengandung koma langsung gagal (ParserError) sebelum sempat dicoba `;`.
    header = content.split("\n", 1)[0]
    comma_cols = [c.strip().strip('"').strip().lower() for c in header.split(",")]
    sep = ";" if ";" in header and "text" not in comma_cols else ","
    df = pd.read_csv(io.StringIO(content), sep=sep)
    df.columns = df.columns.str.strip().str.lower()
    return df


def model_color_scale():
    return alt.Scale(domain=list(MODEL_COLORS), range=list(MODEL_COLORS.values()))


# ---------- Tema Medali: CSS dan potongan HTML ----------
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@600;700&family=JetBrains+Mono:wght@400;600&display=swap');
/* Warna teks dan panel diturunkan dari currentColor (warna teks tema aktif), jadi HTML ini tetap
   terbaca di tema Medali (gelap) maupun tema Light bawaan Streamlit. */
/* Strip tiga warna di atas halaman (batas tegas, bukan gradasi); warna latar header tidak diubah. */
[data-testid="stHeader"] {
  background-image: linear-gradient(90deg, #E0342F 0 33.33%, #F2C230 33.33% 66.66%, #3FB54A 66.66%);
  background-size: 100% 6px; background-repeat: no-repeat; background-position: top;
}
h1, h2, h3, [data-testid="stTab"] p { text-transform: uppercase; letter-spacing: .03em; }
[data-testid="stTab"] p { font-family: 'Chakra Petch', sans-serif; font-weight: 700; font-size: 15px; }
[data-testid="stMetricValue"] { font-family: 'Chakra Petch', sans-serif; }
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"] p {
  color: #0B0B0F; font-family: 'Chakra Petch', sans-serif; font-weight: 700;
  text-transform: uppercase; letter-spacing: .08em;
}
.mono { font-family: 'JetBrains Mono', monospace; }
.muted { color: color-mix(in srgb, currentColor 72%, transparent); }
.kicker { font-family: 'Chakra Petch', sans-serif; font-weight: 700; font-size: 13px;
  letter-spacing: .16em; text-transform: uppercase; color: color-mix(in srgb, #D4A73A 55%, currentColor); }
.medali-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 16px; padding-bottom: 8px; }
.medali-brand { display: flex; align-items: center; gap: 14px; }
.medali-logo { width: 44px; height: 44px; border-radius: 50%; border: 2px solid #D4A73A; background: #0B0B0F;
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 2px; flex-shrink: 0; }
.medali-logo span { width: 10px; height: 10px; border-radius: 50%; }
.medali-title { font-family: 'Chakra Petch', sans-serif; font-weight: 700; font-size: 26px; line-height: 1.1;
  text-transform: uppercase; letter-spacing: .03em; }
.medali-sub { font-size: 14px; margin-top: 2px; color: color-mix(in srgb, currentColor 72%, transparent); }
.pill { display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px;
  border: 1px solid color-mix(in srgb, currentColor 20%, transparent);
  background: color-mix(in srgb, currentColor 6%, transparent); font-size: 13px; }
.pill .dot { width: 8px; height: 8px; border-radius: 50%; }
.medali-card { background: color-mix(in srgb, currentColor 5%, transparent);
  border: 1px solid color-mix(in srgb, currentColor 14%, transparent); border-radius: 16px; padding: 22px;
  display: flex; flex-direction: column; gap: 18px; height: 100%; box-sizing: border-box; }
.card-head { display: flex; justify-content: space-between; align-items: center; gap: 12px;
  font-weight: 700; font-size: 15px; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 8px; }
.card-body { display: flex; flex-wrap: wrap; align-items: center; gap: 24px; }
.coins { display: flex; flex-direction: column; gap: 8px; }
.coin-row { display: flex; align-items: center; gap: 12px; }
/* Hanya koinnya yang diredupkan; label dan angkanya tetap terbaca penuh. */
.coin { width: 48px; height: 48px; border-radius: 50%; border: 3px solid #8C7440; flex-shrink: 0;
  box-shadow: inset 0 0 0 5px rgba(0,0,0,.22); opacity: .38; }
.coin-row.on .coin { border-color: #E8C25A; opacity: 1; }
.coin-label { display: flex; flex-direction: column; font-size: 13px; }
.coin-label b { font-family: 'JetBrains Mono', monospace; font-size: 15px; font-weight: 600; }
.coin-row.on .coin-label { font-weight: 700; }
.verdict { flex: 1; min-width: 180px; display: flex; flex-direction: column; gap: 8px; padding-left: 24px;
  border-left: 1px solid color-mix(in srgb, currentColor 15%, transparent); font-size: 14px; }
.verdict-label { font-family: 'Chakra Petch', sans-serif; font-weight: 700; font-size: 40px; line-height: 1;
  text-transform: uppercase; }
.verdict-label.negative { color: color-mix(in srgb, #E0342F 55%, currentColor); }
.verdict-label.neutral { color: color-mix(in srgb, #F2C230 55%, currentColor); }
.verdict-label.positive { color: color-mix(in srgb, #3FB54A 55%, currentColor); }
.bar { height: 8px; border-radius: 999px; background: color-mix(in srgb, currentColor 15%, transparent); }
.bar > div { height: 8px; border-radius: 999px; }
.banner { display: flex; align-items: center; gap: 16px; padding: 14px 18px; border-radius: 12px;
  background: color-mix(in srgb, #F2C230 14%, transparent);
  border: 1px solid color-mix(in srgb, #D4A73A 55%, transparent); font-size: 15px; line-height: 1.5; }
.banner strong { font-family: 'Chakra Petch', sans-serif; text-transform: uppercase; letter-spacing: .06em; }
.mini-coins { display: flex; flex-shrink: 0; }
.mini-coins span { width: 24px; height: 24px; border-radius: 50%; border: 2px solid #D4A73A; }
.mini-coins span + span { margin-left: -8px; }
.cm { display: grid; grid-template-columns: 96px repeat(3, minmax(0, 1fr)); gap: 6px; }
.cm .h { font-size: 12px; font-weight: 600; display: flex; align-items: center; justify-content: center; gap: 6px;
  color: color-mix(in srgb, currentColor 72%, transparent); }
.cm .r { font-size: 13px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
.cm .c { height: 60px; border-radius: 8px; display: flex; align-items: center; justify-content: center;
  font-family: 'Chakra Petch', sans-serif; font-size: 22px; font-weight: 700; }
.dot-coin { width: 12px; height: 12px; border-radius: 50%; border: 2px solid #D4A73A; flex-shrink: 0; }
</style>
"""


def pct(x: float, digits: int = 1) -> str:
    """Persen gaya Indonesia: koma desimal (0.886 -> '88,6%')."""
    return f"{x * 100:.{digits}f}%".replace(".", ",")


def medal_card(name: str, pred: dict, latency_ms: float) -> str:
    """Kartu hasil satu model: tumpukan tiga koin, koin prediksi menyala."""
    label, conf = pred["label"], pred["confidence"]
    latency = f"{latency_ms:.1f} ms".replace(".", ",")
    rows = "".join(
        f'<div class="coin-row{" on" if l == label else ""}">'
        f'<span class="coin" style="background:{MEDAL[l]};'
        f'{f"box-shadow:inset 0 0 0 5px rgba(0,0,0,.22),0 0 20px {MEDAL[l]}99" if l == label else ""}"></span>'
        f'<span class="coin-label">{LABEL_ID[l]}<b>{pct(pred["probabilities"][l])}</b></span></div>'
        for l in LABELS
    )
    return (
        '<div class="medali-card">'
        f'<div class="card-head"><span><i class="swatch" style="background:{MODEL_FILL[name]}"></i>'
        f'{MODEL_NAMES[name]}</span><span class="mono muted">{latency}</span></div>'
        f'<div class="card-body"><div class="coins">{rows}</div>'
        '<div class="verdict"><span class="muted">Koin menyala</span>'
        f'<span class="verdict-label {label}">{LABEL_ID[label]}</span>'
        f'<span>Keyakinan <b class="mono">{pct(conf)}</b></span>'
        f'<div class="bar"><div style="width:{conf * 100:.1f}%;background:{MODEL_FILL[name]}"></div></div>'
        '</div></div></div>'
    )


def confusion_html(name: str, matrix: list[list[int]]) -> str:
    """Confusion matrix sebagai grid koin; warna makin pekat = porsi makin besar dalam barisnya."""
    cells = ['<span></span>'] + [
        f'<span class="h"><i class="dot-coin" style="background:{MEDAL[l]}"></i>{LABEL_ID[l]}</span>'
        for l in LABELS
    ]
    for i, row in enumerate(matrix):
        total = sum(row) or 1
        cells.append(f'<span class="r"><i class="dot-coin" style="background:{MEDAL[LABELS[i]]}"></i>'
                     f'{LABEL_ID[LABELS[i]]}</span>')
        for j, v in enumerate(row):
            share = v / total
            border = ("2px solid #D4A73A" if i == j
                      else "1px solid color-mix(in srgb, currentColor 14%, transparent)")
            color = MODEL_STRONG_TEXT[name] if share > 0.5 else "inherit"
            cells.append(f'<span class="c" style="background:rgba({MODEL_RGB[name]},'
                         f'{0.08 + share * 0.82:.3f});border:{border};color:{color}">{v}</span>')
    return (f'<div class="card-head" style="margin-bottom:10px"><span><i class="swatch" '
            f'style="background:{MODEL_FILL[name]}"></i>{MODEL_NAMES[name]}</span></div>'
            f'<div class="cm">{"".join(cells)}</div>')


# ---------- Header ----------
st.html(THEME_CSS)
api_ok = bool(api_models())
if api_ok:
    backend = f'API <span class="mono">{html.escape(API_URL.split("//")[-1])}</span>'
    dot = "#3FB54A"
else:
    backend = "model lokal" + (" (API tidak terhubung)" if API_URL else "")
    dot = "#F2C230"
st.html(
    '<div class="medali-head"><div class="medali-brand">'
    '<div class="medali-logo" aria-hidden="true"><span style="background:#E0342F"></span>'
    '<span style="background:#F2C230"></span><span style="background:#3FB54A"></span></div>'
    '<div><div class="medali-title">Sentimen Review Indonesia</div>'
    '<div class="medali-sub">Baseline TF-IDF + Logistic Regression vs IndoBERT '
    '(indobenchmark/indobert-base-p1) · dataset SmSA (IndoNLU)</div></div></div>'
    f'<span class="pill"><span class="dot" style="background:{dot};box-shadow:0 0 8px {dot}"></span>'
    f'Backend: {backend}</span></div>'
)

models_ready = available_models()
if "indobert" not in models_ready:
    reason = "" if api_models() else f": {local_models()[1]}"
    st.warning(
        f"IndoBERT tidak tersedia{reason}. Hanya baseline yang dipakai. Latih dengan "
        "`scripts/train_indobert.py` atau set env `INDOBERT_MODEL=<user>/<repo>` (lihat DEPLOY.md)."
    )

tab_single, tab_batch, tab_compare = st.tabs(["Coba Prediksi", "Batch", "Perbandingan Model"])

# ---------- Tab 1: satu teks ----------
with tab_single:
    if "text" not in st.session_state:
        st.session_state.text = EXAMPLES[0]

    st.html('<span class="kicker">Masukkan review · pindai · baca kombinasinya</span>')
    st.markdown("## Satu review, tiga medali")
    st.caption("Setiap model menyalakan satu dari tiga koin: merah untuk Negatif, kuning untuk Netral, "
               "hijau untuk Positif.")
    st.write("Contoh cepat:")
    cols = st.columns(len(EXAMPLES))
    for col, ex in zip(cols, EXAMPLES):
        if col.button(ex if len(ex) <= 28 else ex[:26] + "…", help=ex, width="stretch"):
            st.session_state.text = ex

    text = st.text_area("Tulis review", key="text", height=100, max_chars=MAX_TEXT_CHARS)

    if not text.strip():
        st.info("Tulis sebuah review untuk melihat prediksinya.")
    else:
        # Semua tab dieksekusi tiap rerun; simpan hasil terakhir supaya interaksi di tab lain
        # (mis. tombol batch) tidak memicu prediksi ulang teks yang sama.
        if st.session_state.get("single_key") != (text, tuple(models_ready)):
            with st.spinner("Memprediksi…"):
                st.session_state.single_res = predict([text])
            st.session_state.single_key = (text, tuple(models_ready))
        res = st.session_state.single_res
        shown = list(res)

        if len(shown) == 2:
            b, i = (res[m]["predictions"][0]["label"] for m in shown)
            if b != i:
                st.html(
                    '<div class="banner" role="status"><span class="mini-coins" aria-hidden="true">'
                    f'<span style="background:{MEDAL[b]}"></span><span style="background:{MEDAL[i]}"></span></span>'
                    '<div><strong>Kombinasi tidak cocok.</strong> '
                    f'Baseline menyalakan koin <b>{LABEL_ID[b]}</b>, IndoBERT menyalakan koin '
                    f'<b>{LABEL_ID[i]}</b>. Kalimat ironis atau ambigu sering mengecoh model yang hanya '
                    'menghitung kata.'
                    '</div></div>'
                )

        # Probabilitas tiap kelas tertulis di samping koinnya, jadi tidak perlu chart terpisah.
        for col, name in zip(st.columns(len(shown)), shown):
            with col:
                st.html(medal_card(name, res[name]["predictions"][0], res[name]["latency_ms"]))

# ---------- Tab 2: batch ----------
with tab_batch:
    st.html('<span class="kicker">Pindai banyak sekaligus</span>')
    st.markdown("## Kumpulkan semua medalinya")
    st.caption("Tempel beberapa review (satu per baris) atau unggah CSV dengan kolom `text` "
               "(pemisah `,` atau `;`).")
    raw = st.text_area("Review (satu per baris)", height=150, value="\n".join(EXAMPLES))
    upload = st.file_uploader("…atau unggah CSV", type="csv")

    if st.button("Pindai semua", type="primary", icon=":material/toll:"):
        st.session_state.pop("batch", None)
        texts, error = [], None
        if upload is not None:
            try:
                df_in = read_csv_upload(upload)
            except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
                df_in, error = None, f"CSV tidak bisa dibaca: {e}"
            if df_in is not None and "text" not in df_in.columns:
                error = "CSV harus punya kolom `text`."
            elif df_in is not None:
                texts = df_in["text"].dropna().astype(str).tolist()  # sel kosong bukan review "nan"
        else:
            texts = raw.splitlines()

        texts = [t.strip() for t in texts if t.strip()]
        notes = []
        if len(texts) > MAX_ROWS:
            notes.append(f"Hanya {MAX_ROWS} dari {len(texts)} review pertama yang diproses.")
            texts = texts[:MAX_ROWS]
        n_long = sum(len(t) > MAX_TEXT_CHARS for t in texts)
        if n_long:
            notes.append(f"{n_long} review dipotong ke {MAX_TEXT_CHARS} karakter.")
            texts = [t[:MAX_TEXT_CHARS] for t in texts]

        if error:
            st.error(error)
        elif not texts:
            st.info("Tidak ada teks untuk diprediksi.")
        else:
            with st.spinner(f"Memprediksi {len(texts)} review…"):
                res = predict(texts)
            df = pd.DataFrame({"text": texts})
            for m in res:
                df[f"{m}_label"] = [p["label"] for p in res[m]["predictions"]]
                df[f"{m}_confidence"] = [round(p["confidence"], 4) for p in res[m]["predictions"]]
            if len(res) == 2:
                df["sepakat"] = df["baseline_label"] == df["indobert_label"]
            # Disimpan di session_state supaya hasil tidak hilang saat rerun (mis. klik tombol unduh).
            st.session_state.batch = {
                "df": df, "models": list(res), "notes": notes,
                "latency": {m: res[m]["latency_ms"] for m in res},
            }

    batch = st.session_state.get("batch")
    if batch:
        df, shown = batch["df"], batch["models"]
        for note in batch["notes"]:
            st.info(note)

        a, b, c = st.columns(3)
        a.metric("Jumlah review", len(df))
        if "sepakat" in df:
            b.metric("Kombinasi cocok", pct(df["sepakat"].mean(), 0),
                     f"{int(df['sepakat'].sum())} dari {len(df)} review", delta_color="off", delta_arrow="off")
        c.metric("Latensi total (" + " / ".join(MODEL_NAMES[m] for m in shown) + ")",
                 " / ".join(f"{batch['latency'][m]:.0f}" for m in shown) + " ms")

        dist = pd.DataFrame([
            {"Model": MODEL_NAMES[m], "Kelas": LABEL_ID[l], "Jumlah": int((df[f"{m}_label"] == l).sum())}
            for m in shown for l in LABELS
        ])
        st.altair_chart(
            alt.Chart(dist, title="Distribusi prediksi")
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("Kelas:N", sort=[LABEL_ID[l] for l in LABELS], title=None, axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("Model:N", sort=list(MODEL_COLORS)),
                y=alt.Y("Jumlah:Q", title="Jumlah review", axis=alt.Axis(tickMinStep=1)),
                color=alt.Color("Model:N", scale=model_color_scale(), legend=alt.Legend(orient="top", title=None)),
                tooltip=["Model", "Kelas", "Jumlah"],
            )
            .properties(height=260),
            width="stretch",
        )
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button("Unduh hasil (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                           "hasil_sentimen.csv", "text/csv", icon=":material/download:")

# ---------- Tab 3: perbandingan ----------
with tab_compare:
    metrics = load_metrics()
    if len(metrics) < 2:
        st.info("Jalankan `scripts/train_baseline.py` dan `scripts/train_indobert.py` dulu untuk melihat perbandingan.")
    else:
        base, bert = metrics["baseline"]["test"], metrics["indobert"]["test"]

        def poin(x: float) -> str:
            return f"{x * 100:+.1f} poin".replace(".", ",")

        n_test = sum(map(sum, base["confusion_matrix"]["matrix"]))
        st.html(f'<span class="kicker">Split test SmSA · {n_test} review</span>')
        diff = bert["macro_f1"] - base["macro_f1"]
        verdict = "unggul" if diff > 0 else "tertinggal" if diff < 0 else "imbang"
        selisih = f" {poin(abs(diff))[1:]}" if diff else ""  # tanpa tanda +/-; arahnya sudah di kata kerja
        st.markdown(f"## IndoBERT {verdict}{selisih} macro-F1")
        gains = {l: bert["report"][l]["f1-score"] - base["report"][l]["f1-score"] for l in LABELS}
        top = max(gains, key=gains.get)
        a, b, c, d = st.columns(4)
        a.metric("Macro-F1 IndoBERT", pct(bert["macro_f1"]), poin(bert["macro_f1"] - base["macro_f1"]) + " vs baseline")
        b.metric("Akurasi IndoBERT", pct(bert["accuracy"]), poin(bert["accuracy"] - base["accuracy"]) + " vs baseline")
        c.metric("Macro-F1 baseline", pct(base["macro_f1"]), f"akurasi {pct(base['accuracy'])}",
                 delta_color="off", delta_arrow="off")
        if gains[top] > 0:
            d.metric("Koin paling terdongkrak", LABEL_ID[top], poin(gains[top]) + " F1")
        else:
            d.metric("Koin paling terdongkrak", "Tidak ada", "F1 IndoBERT tidak naik di kelas mana pun",
                     delta_color="off", delta_arrow="off")

        f1_rows = [
            {"Model": MODEL_NAMES[m], "Metrik": name, "F1": val}
            for m in MODEL_NAMES
            for name, val in [("Macro-F1", metrics[m]["test"]["macro_f1"])]
            + [(LABEL_ID[l], metrics[m]["test"]["report"][l]["f1-score"]) for l in LABELS]
        ]
        order = ["Macro-F1"] + [LABEL_ID[l] for l in LABELS]
        st.altair_chart(
            alt.Chart(pd.DataFrame(f1_rows), title="F1 per kelas — kelas Netral paling diuntungkan IndoBERT")
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("Metrik:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("Model:N", sort=list(MODEL_COLORS)),
                y=alt.Y("F1:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                color=alt.Color("Model:N", scale=model_color_scale(), legend=alt.Legend(orient="top", title=None)),
                tooltip=["Model", "Metrik", alt.Tooltip("F1:Q", format=".1%")],
            )
            .properties(height=300),
            width="stretch",
        )

        table = pd.DataFrame([
            {
                "Model": MODEL_NAMES[m],
                "Akurasi": pct(metrics[m]["test"]["accuracy"]),
                "Macro-F1": pct(metrics[m]["test"]["macro_f1"]),
                **{f"F1 {LABEL_ID[l]}": pct(metrics[m]["test"]["report"][l]["f1-score"]) for l in LABELS},
                "Waktu training": (f"{metrics[m]['train_seconds']:.1f} detik" if metrics[m]["train_seconds"] < 120
                                   else f"{metrics[m]['train_seconds'] / 60:.1f} menit").replace(".", ","),
                "Inferensi / review": f"{metrics[m]['inference_ms_per_sample']:.2f} ms".replace(".", ","),
            }
            for m in MODEL_NAMES
        ])
        st.dataframe(table, width="stretch", hide_index=True)

        st.subheader("Confusion matrix")
        st.caption("Baris = medali asli, kolom = medali tebakan. Makin terang = porsi makin besar dalam barisnya.")
        cols = st.columns(2, gap="large")
        for col, m in zip(cols, MODEL_NAMES):
            with col:
                st.html(confusion_html(m, metrics[m]["test"]["confusion_matrix"]["matrix"]))

        st.caption(
            "Trade-off: IndoBERT jauh lebih akurat, tetapi ~25× lebih lambat per review dan modelnya ~476 MB, "
            "sedangkan baseline hanya ~2 MB dan cukup dijalankan di CPU."
        )
