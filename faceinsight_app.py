from __future__ import annotations
"""FaceInsight – Start: streamlit run faceinsight_app.py
Benötigt: pip install streamlit mediapipe==0.10.14 opencv-python-headless numpy pillow"""

# ===== models =====
from dataclasses import dataclass, field
from enum import Enum


class Category(str, Enum):
    POSITIVE = "Positive Merkmale"
    NEUTRAL = "Beobachtungen"
    NOTE = "Mögliche Auffälligkeiten (Abklärung optional)"


@dataclass
class Quality:
    score: float                     # 0..1, Fotoqualität / Messbarkeit – KEINE Diagnosewahrscheinlichkeit
    issues: list[str] = field(default_factory=list)
    yaw_ratio: float = 0.0           # 1.0 = exakt frontal, ~0 = Profil
    roll_deg: float = 0.0

    @property
    def level(self) -> str:
        return "hoch" if self.score >= 0.75 else "mittel" if self.score >= 0.5 else "niedrig"


@dataclass
class Measurement:
    key: str
    label: str
    value: float
    unit: str
    reference: str                   # Orientierungsbereich als Text, ausdrücklich keine Norm
    explanation: str


@dataclass
class Finding:
    category: Category
    title: str
    text: str
    seen: str                        # Was ist tatsächlich sichtbar/gemessen?
    unsure: str                      # Was kann ein Foto NICHT sagen?
    reliability: str                 # hoch / mittel / niedrig (Messzuverlässigkeit)


@dataclass
class Report:
    adult: bool
    frontal_quality: Quality | None
    profile_quality: Quality | None
    profile_usable: bool
    measurements: list[Measurement]
    findings: list[Finding]
    care_tips: list[tuple[str, str]]
    style_tips: list[tuple[str, str]]
    medical_info: list[tuple[str, str]]
    limitations: list[str]

# ===== landmarks =====
"""Landmark-Erkennung (MediaPipe FaceMesh). Lazy imports, damit die Mathematik ohne Modelle testbar bleibt."""
import numpy as np


class FaceDetectionError(Exception):
    pass


def detect_landmarks(image_bgr: np.ndarray) -> np.ndarray:
    """Gibt (468, 2) Pixelkoordinaten zurück. Wirft FaceDetectionError bei 0 oder >1 Gesichtern."""
    import cv2
    import mediapipe as mp

    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=2, refine_landmarks=True, min_detection_confidence=0.5
    ) as mesh:
        res = mesh.process(rgb)
    if not res.multi_face_landmarks:
        raise FaceDetectionError("Es wurde kein Gesicht sicher erkannt.")
    if len(res.multi_face_landmarks) > 1:
        raise FaceDetectionError("Es wurden mehrere Gesichter erkannt. Bitte ein Foto mit nur einer Person verwenden.")
    pts = np.array([[p.x * w, p.y * h] for p in res.multi_face_landmarks[0].landmark[:468]], dtype=float)
    return pts

# ===== quality =====
import math
import numpy as np

NOSE, L_CHEEK, R_CHEEK, L_EYE_OUT, R_EYE_OUT = 1, 234, 454, 33, 263


def _yaw_ratio(p: np.ndarray) -> float:
    dl = abs(p[NOSE][0] - p[L_CHEEK][0])
    dr = abs(p[R_CHEEK][0] - p[NOSE][0])
    return min(dl, dr) / max(dl, dr, 1e-6)


def _roll(p: np.ndarray) -> float:
    d = p[R_EYE_OUT] - p[L_EYE_OUT]
    return math.degrees(math.atan2(d[1], d[0]))


def assess(image_bgr: np.ndarray, pts: np.ndarray, view: str) -> Quality:
    import cv2
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    bright = float(gray.mean())
    face_w = pts[:, 0].max() - pts[:, 0].min()
    yaw = _yaw_ratio(pts)
    roll = _roll(pts)

    score, issues = 1.0, []
    if sharp < 60:
        score -= 0.25; issues.append("Das Foto wirkt unscharf.")
    if not 70 <= bright <= 190:
        score -= 0.15; issues.append("Die Belichtung ist zu dunkel oder zu hell.")
    if face_w < 0.25 * w:
        score -= 0.15; issues.append("Das Gesicht ist im Bild recht klein.")
    if view == "front":
        if yaw < 0.85:
            score -= 0.30; issues.append("Der Kopf ist nicht ganz frontal gedreht – Symmetrie- und Breitenwerte werden verfälscht.")
        if abs(roll) > 5:
            score -= 0.10; issues.append(f"Der Kopf ist leicht geneigt ({roll:.1f}°).")
    else:
        if yaw > 0.45:
            score -= 0.40; issues.append("Das Profilfoto ist nicht seitlich genug aufgenommen.")
    return Quality(max(score, 0.0), issues, yaw, roll)

# ===== measure =====
"""Proportionen aus Frontal-Landmarks. Alle Referenzbereiche sind weite Orientierungen, keine Normen oder Schönheitsideale."""
import numpy as np

TOP, GLABELLA, SUBNASALE, CHIN = 10, 9, 2, 152
L_CHEEK, R_CHEEK = 234, 454
L_JAW, R_JAW = 58, 288
L_EYE_IN, R_EYE_IN, L_EYE_OUT, R_EYE_OUT = 133, 362, 33, 263
L_ALAR, R_ALAR = 129, 358
L_MOUTH, R_MOUTH = 61, 291
SYM_PAIRS = [(L_EYE_OUT, R_EYE_OUT), (L_EYE_IN, R_EYE_IN), (L_MOUTH, R_MOUTH),
             (L_CHEEK, R_CHEEK), (L_JAW, R_JAW), (70, 300), (105, 334)]


def _d(p, a, b) -> float:
    return float(np.linalg.norm(p[a] - p[b]))


def asymmetry_percent(p: np.ndarray) -> float:
    """Mittlerer Abstandsunterschied gepaarter Punkte zur Mittellinie (Stirn–Kinn), in % der Gesichtsbreite."""
    a, b = p[TOP], p[CHIN]
    axis = (b - a) / np.linalg.norm(b - a)
    normal = np.array([-axis[1], axis[0]])
    diffs = []
    for l, r in SYM_PAIRS:
        dl = abs(np.dot(p[l] - a, normal))
        dr = abs(np.dot(p[r] - a, normal))
        diffs.append(abs(dl - dr))
    return 100.0 * float(np.mean(diffs)) / _d(p, L_CHEEK, R_CHEEK)


def measure_front(p: np.ndarray) -> list[Measurement]:
    width = _d(p, L_CHEEK, R_CHEEK)
    eye_w = (_d(p, L_EYE_IN, L_EYE_OUT) + _d(p, R_EYE_IN, R_EYE_OUT)) / 2
    return [
        Measurement("face_ratio", "Gesichtsform (Höhe : Breite)", _d(p, TOP, CHIN) / width, "",
                    "häufig 1,1–1,5",
                    "Verhältnis von Stirn-Kinn-Länge zur Jochbeinbreite. Stirnansatz/Haare werden nicht erfasst."),
        Measurement("mid_lower", "Mittel- zu Untergesicht", _d(p, GLABELLA, SUBNASALE) / _d(p, SUBNASALE, CHIN), "",
                    "häufig 0,75–1,25",
                    "Abstand Augenbrauenmitte–Nasenbasis im Verhältnis zu Nasenbasis–Kinn. Das obere Drittel ist per Foto nicht zuverlässig messbar."),
        Measurement("eye_spacing", "Augenabstand (innen) zur Augenbreite", _d(p, L_EYE_IN, R_EYE_IN) / eye_w, "",
                    "häufig 0,9–1,25",
                    "Innerer Augenabstand geteilt durch mittlere Augenbreite."),
        Measurement("mouth_nose", "Mundbreite zu Nasenflügelbreite", _d(p, L_MOUTH, R_MOUTH) / _d(p, L_ALAR, R_ALAR), "",
                    "häufig 1,2–1,8",
                    "Verhältnis der Mundwinkelbreite zur Nasenflügelbreite."),
        Measurement("jaw_cheek", "Kieferwinkel- zu Jochbeinbreite", _d(p, L_JAW, R_JAW) / width, "",
                    "häufig 0,70–0,92",
                    "Breite im Bereich der Kieferwinkel im Verhältnis zur Wangenbreite."),
        Measurement("asymmetry", "Links-rechts-Unterschied", asymmetry_percent(p), "%",
                    "kleine Unterschiede (unter ca. 4 %) sind normal",
                    "Alle Gesichter sind leicht asymmetrisch. Kopfdrehung und Mimik beeinflussen den Wert stark."),
    ]

# ===== content =====
"""Redaktionelle Inhalte. Bewusst allgemein gehalten; keine Diagnosen, keine Produktempfehlungen."""

CARE = [
    ("Sonnenschutz", "Täglich ein Sonnenschutzmittel (LSF 30+) im Gesicht ist die am besten belegte Hautpflege-Maßnahme."),
    ("Milde Reinigung", "Ein- bis zweimal täglich mit lauwarmem Wasser und einem milden Reiniger; nicht zu stark rubbeln."),
    ("Feuchtigkeit", "Eine leichte Feuchtigkeitspflege passend zum Hauttyp (trocken, normal, ölig) stärkt die Hautbarriere."),
    ("Schlaf & Wasser", "Ausreichend Schlaf und Flüssigkeit wirken sich spürbar auf Hautbild und Augenpartie aus."),
]

STYLE_BY_SHAPE = {
    "länglich": ("Länglichere Gesichtsform", "Seitlich mehr Volumen (Stufen, Wellen) und Pony oder Seitenscheitel lassen das Gesicht optisch breiter wirken. Breite Brillenfassungen können ausgleichen."),
    "ausgewogen": ("Ausgewogene Gesichtsform", "Die meisten Frisuren- und Brillenformen funktionieren – hier entscheiden Geschmack und Haartyp."),
    "rundlich": ("Rundlichere Gesichtsform", "Mehr Höhe am Oberkopf und eckigere Brillenfassungen setzen optisch Kontraste. Reine Geschmacksfrage."),
}

MEDICAL = [
    ("Kiefer & Biss", "Fragen zu Zahnstellung, Biss oder Kieferposition klärt eine kieferorthopädische Untersuchung (Zahnarzt/Kieferorthopäde) mit Röntgen- oder Modellanalyse. Ein Foto kann die Lage von Ober- und Unterkiefer nicht zuverlässig bestimmen."),
    ("Haut", "Anhaltende Hautveränderungen, sich verändernde Muttermale oder starke Akne: Hautärztin/Hautarzt."),
    ("Nase & Atmung", "Dauerhaft behinderte Nasenatmung: HNO-Ärztin/-Arzt."),
    ("Ästhetische Eingriffe", "Diese Informationen sind keine Empfehlung für Eingriffe. Bei Kinn-, Nasen- oder Kieferfragen immer ausführlich und unabhängig ärztlich beraten lassen."),
]

LIMITATIONS = [
    "Die Analyse beruht auf zwei Fotos und geschätzten Gesichtspunkten (Landmarks) – sie ist keine medizinische Diagnose.",
    "Kamerawinkel, Brennweite, Mimik, Haare und Licht verändern Messwerte spürbar.",
    "Referenzbereiche sind weite Orientierungswerte, keine Normen und keine Schönheitsideale.",
    "Die angezeigte Messzuverlässigkeit beschreibt nur die Foto-Qualität, nicht die Wahrscheinlichkeit einer Erkrankung.",
]

# ===== report =====

RANGES = {
    "face_ratio": (1.1, 1.5), "mid_lower": (0.75, 1.25), "eye_spacing": (0.9, 1.25),
    "mouth_nose": (1.2, 1.8), "jaw_cheek": (0.70, 0.92),
}
UNSURE = "Ein einzelnes Foto kann dies nicht zuverlässig beurteilen."


def _shape(ratio: float) -> str:
    return "länglich" if ratio > 1.45 else "rundlich" if ratio < 1.2 else "ausgewogen"


def build_report(adult: bool, front_q: Quality | None, front_m: list[Measurement] | None,
                 side_q: Quality | None) -> Report:
    m = {x.key: x for x in (front_m or [])}
    rel = front_q.level if front_q else "niedrig"
    findings: list[Finding] = []
    profile_usable = bool(side_q and side_q.score >= 0.5)

    for key, x in m.items():
        if key == "asymmetry":
            continue
        lo, hi = RANGES[key]
        inside = lo <= x.value <= hi
        if inside:
            findings.append(Finding(Category.POSITIVE, f"{x.label}: im häufigen Bereich",
                f"Der Wert liegt mit {x.value:.2f} im häufig beobachteten Bereich ({x.reference}).",
                f"Gemessen: {x.value:.2f}. {x.explanation}", UNSURE, rel))
        else:
            findings.append(Finding(Category.NEUTRAL, f"{x.label}: individuelle Ausprägung",
                f"Der Wert liegt mit {x.value:.2f} außerhalb des häufigen Bereichs ({x.reference}). Das ist eine Variante, kein Mangel.",
                f"Gemessen: {x.value:.2f}. {x.explanation}", UNSURE, rel))

    if adult and "asymmetry" in m:
        a = m["asymmetry"].value
        if front_q and front_q.yaw_ratio < 0.9:
            findings.append(Finding(Category.NEUTRAL, "Symmetrie: nicht belastbar",
                "Wegen der Kopfdrehung im Foto ist keine verlässliche Aussage zur Symmetrie möglich.",
                f"Frontalitätswert {front_q.yaw_ratio:.2f} (1,0 = frontal).", UNSURE, "niedrig"))
        elif a > 6:
            findings.append(Finding(Category.NOTE, "Sichtbarer Links-rechts-Unterschied",
                f"Im Foto zeigt sich ein Unterschied von ca. {a:.1f} %. Mögliche Ursachen: Kopfhaltung, Mimik, Haare, natürliche Variation. Eine Abklärung ist nur nötig, wenn dich etwas funktionell stört.",
                f"Mittlerer Mittellinien-Unterschied {a:.1f} % der Gesichtsbreite.", UNSURE, rel))
        else:
            findings.append(Finding(Category.POSITIVE, "Symmetrie: unauffällig",
                f"Der Links-rechts-Unterschied ist mit ca. {a:.1f} % gering.",
                f"Mittlerer Mittellinien-Unterschied {a:.1f} %.", UNSURE, rel))

    if "face_ratio" in m:
        shape = _shape(m["face_ratio"].value)
        style = [STYLE_BY_SHAPE[shape]]
    else:
        style = []
    style.append(("Gepflegter Gesamteindruck", "Haarschnitt, Augenbrauenform und Brille wirken oft stärker als Proportionen. Probiere aus, was sich für dich gut anfühlt."))

    medical = list(MEDICAL) if adult else [MEDICAL[0], MEDICAL[1]]
    limits = list(LIMITATIONS)
    if not profile_usable:
        limits.append("Das Profilfoto war für Messungen nicht geeignet; Aussagen zu Kiefer und Profil sind deshalb nicht möglich.")
    if not adult:
        limits.append("Jugendschutz-Modus: Es werden nur neutrale Beobachtungen gezeigt, keine Auffälligkeiten und keine Bewertungen.")

    return Report(adult, front_q, side_q, profile_usable, list(m.values()), findings,
                  CARE, style, medical, limits)


def to_markdown(r: Report) -> str:
    out = ["# FaceInsight – Analysebericht", "", "> Keine medizinische Diagnose. Kein Ranking. Orientierung, keine Norm.", ""]
    for cat in Category:
        items = [f for f in r.findings if f.category == cat]
        if not items:
            continue
        out += [f"## {cat.value}", ""]
        for f in items:
            out += [f"### {f.title}", f.text, f"- Sichtbar/gemessen: {f.seen}", f"- Unsicherheit: {f.unsure}",
                    f"- Messzuverlässigkeit (Fotoqualität): {f.reliability}", ""]
    for title, items in (("Pflege", r.care_tips), ("Styling", r.style_tips), ("Medizinische Informationen", r.medical_info)):
        out += [f"## {title}", ""] + [f"- **{a}:** {b}" for a, b in items] + [""]
    out += ["## Grenzen der Analyse", ""] + [f"- {l}" for l in r.limitations]
    return "\n".join(out)

# ===== visual =====
import numpy as np

KEY = [10, 9, 2, 152, 234, 454, 58, 288, 133, 362, 33, 263, 129, 358, 61, 291]


def annotate(image_bgr: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Zeichnet Messpunkte und Mittellinie, gibt RGB zurück."""
    import cv2
    img = image_bgr.copy()
    r = max(2, img.shape[1] // 200)
    cv2.line(img, tuple(pts[10].astype(int)), tuple(pts[152].astype(int)), (255, 200, 0), max(1, r // 2))
    for i in KEY:
        cv2.circle(img, tuple(pts[i].astype(int)), r, (0, 220, 120), -1)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ===== pipeline =====
import io
import numpy as np
from PIL import Image, ImageOps


def load_image(data: bytes, max_side: int = 1600) -> np.ndarray:
    """Lädt Bild, korrigiert EXIF-Drehung (entfernt dabei Metadaten wie GPS), skaliert und gibt BGR zurück."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((max_side, max_side))
    return np.array(img)[:, :, ::-1].copy()


def analyze(front_bytes: bytes, side_bytes: bytes, adult: bool) -> tuple[Report, np.ndarray, np.ndarray | None, list[str]]:
    warnings: list[str] = []
    front = load_image(front_bytes)
    fp = detect_landmarks(front)               # wirft FaceDetectionError
    fq = assess(front, fp, "front")
    fm = measure_front(fp)

    side_q, side_vis = None, None
    side = load_image(side_bytes)
    try:
        sp = detect_landmarks(side)
        side_q = assess(side, sp, "side")
        side_vis = annotate(side, sp)
    except FaceDetectionError as e:
        warnings.append(f"Profilfoto: {e} Kieferbezogene Aussagen sind nicht möglich.")
    report = build_report(adult, fq, fm, side_q)
    return report, annotate(front, fp), side_vis, warnings

# ===== app =====
import streamlit as st

st.set_page_config(page_title="FaceInsight", page_icon="🔍", layout="wide")
st.title("🔍 FaceInsight")
st.caption("Transparente Gesichtsanalyse mit Unsicherheitsangaben – keine Diagnose, kein Schönheitsranking.")

with st.sidebar:
    st.header("Vor dem Start")
    age = st.number_input("Alter", 8, 100, 25)
    adult = age >= 18
    if not adult:
        st.info("Jugendschutz-Modus: Du siehst nur neutrale Beobachtungen, Pflege- und Allgemeintipps.")
    consent = st.checkbox("Ich bin einverstanden, dass meine Fotos nur im Arbeitsspeicher verarbeitet und nicht gespeichert werden. Bei unter 18 Jahren: Eltern/Erziehungsberechtigte sind einverstanden.")
    st.caption("Die App ersetzt keine ärztliche Beratung.")

c1, c2 = st.columns(2)
front = c1.file_uploader("1 · Frontalfoto (neutraler Ausdruck, Haare aus der Stirn)", type=["jpg", "jpeg", "png"])
side = c2.file_uploader("2 · Seitenfoto (Profil, Blick geradeaus)", type=["jpg", "jpeg", "png"])

if st.button("Analyse starten", type="primary", disabled=not (front and side and consent)):
    with st.spinner("Analysiere …"):
        try:
            st.session_state["result"] = analyze(front.getvalue(), side.getvalue(), adult)
        except FaceDetectionError as e:
            st.session_state.pop("result", None)
            st.error(f"Frontalfoto: {e}")
if not consent:
    st.warning("Bitte zuerst in der Seitenleiste zustimmen.")

if "result" in st.session_state:
    report, front_vis, side_vis, warns = st.session_state["result"]
    for w in warns:
        st.warning(w)
    tabs = st.tabs(["Übersicht", "Messwerte", "Fotoqualität", "Pflege & Styling", "Medizinische Infos", "Grenzen"])

    with tabs[0]:
        i1, i2 = st.columns(2)
        i1.image(front_vis, caption="Frontal: verwendete Messpunkte", use_container_width=True)
        if side_vis is not None:
            i2.image(side_vis, caption="Profil: erkannte Punkte", use_container_width=True)
        for cat in Category:
            items = [f for f in report.findings if f.category == cat]
            if not items:
                continue
            st.subheader(cat.value)
            for f in items:
                with st.expander(f.title):
                    st.write(f.text)
                    st.markdown(f"**Was ist sichtbar?** {f.seen}")
                    st.markdown(f"**Unsicherheit:** {f.unsure}")
                    st.markdown(f"**Messzuverlässigkeit (Fotoqualität):** {f.reliability}")
        st.download_button("Bericht herunterladen (Markdown)", to_markdown(report), "faceinsight_bericht.md")

    with tabs[1]:
        for m in report.measurements:
            if m.key == "asymmetry" and not report.adult:
                continue
            st.metric(m.label, f"{m.value:.2f}{(' ' + m.unit) if m.unit else ''}", help=m.explanation)
            st.caption(f"Orientierung: {m.reference} (keine Norm)")

    with tabs[2]:
        for name, q in (("Frontalfoto", report.frontal_quality), ("Profilfoto", report.profile_quality)):
            if q:
                st.markdown(f"**{name}:** Messzuverlässigkeit **{q.level}** ({q.score:.0%})")
                st.progress(q.score)
                for issue in q.issues:
                    st.write(f"• {issue}")
        st.caption("Dieser Wert beschreibt nur die Foto-Qualität – keine Wahrscheinlichkeit für Befunde.")

    with tabs[3]:
        st.subheader("Pflege")
        for a, b in report.care_tips: st.markdown(f"**{a}** – {b}")
        st.subheader("Styling")
        for a, b in report.style_tips: st.markdown(f"**{a}** – {b}")

    with tabs[4]:
        for a, b in report.medical_info: st.markdown(f"**{a}** – {b}")

    with tabs[5]:
        for l in report.limitations: st.write(f"• {l}")