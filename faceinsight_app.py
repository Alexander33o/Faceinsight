from __future__ import annotations
import base64, io, math, tempfile
from pathlib import Path
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

st.set_page_config(page_title="FaceInsight", page_icon="🔍", layout="centered")

# ───────────────────────────── Styling ─────────────────────────────
CSS = """
<style>
#MainMenu,footer{visibility:hidden}
.block-container{padding-top:1.2rem;max-width:760px}
.hero h1{font-size:2rem;margin:0;background:linear-gradient(90deg,#8e7dff,#00d4ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero p{color:#9aa0c3;margin:.2rem 0 1rem}
[data-testid="stFileUploaderDropzone"]{border:2px dashed #4b4f78;border-radius:18px;background:linear-gradient(160deg,#171a2b,#10121e);padding:1.1rem}
[data-testid="stFileUploaderDropzone"] button{border-radius:999px;background:#6c5ce7;color:#fff;border:0}
[data-testid="stImage"] img{border-radius:16px;border:1px solid #2c3050}
.card{background:#12142200;background:linear-gradient(160deg,#171a2b,#10121e);border:1px solid #2c3050;border-radius:20px;padding:18px;margin:10px 0}
.big{font-size:4.2rem;font-weight:800;line-height:1;background:linear-gradient(90deg,#8e7dff,#00d4ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.badge{display:inline-block;padding:4px 14px;border-radius:999px;background:#6c5ce7;color:#fff;font-weight:700;margin-left:8px;vertical-align:middle}
.muted{color:#9aa0c3;font-size:.85rem}
.ladder div{display:flex;justify-content:space-between;padding:5px 10px;border-radius:8px;font-size:.9rem;color:#9aa0c3}
.ladder div.on{background:#6c5ce7;color:#fff;font-weight:700}
.row{margin:10px 0}.row .t{display:flex;justify-content:space-between;font-size:.9rem}
.bar{height:7px;border-radius:5px;background:#23263f;overflow:hidden;margin-top:4px}.bar i{display:block;height:100%}
.warn{border-left:4px solid #ff7675;background:#2a1618;border-radius:8px;padding:10px 12px;font-size:.9rem}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

# ───────────────────────── Editor-Komponente (JS) ─────────────────────────
EDITOR_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0;padding:0;background:transparent;font-family:-apple-system,system-ui,sans-serif;color:#e8e8f0}
#bar{display:flex;gap:8px;padding:4px 0 8px;flex-wrap:wrap}
.b{background:#1b1d2b;border:1px solid #34374d;color:#cfd2ea;border-radius:999px;padding:6px 14px;font-size:13px}
.b.on{background:#6c5ce7;border-color:#6c5ce7;color:#fff}
canvas{width:100%;height:auto;display:block;border-radius:16px;touch-action:pan-y}
#hint{font-size:12px;color:#8a8fb0;padding:6px 2px}
</style></head><body>
<div id="bar"><button class="b on" id="bl">Linien</button><button class="b on" id="bp">Punkte</button><button class="b" id="bn">Namen</button></div>
<canvas id="c"></canvas><div id="hint">Punkt antippen und ziehen – die Lupe zeigt die genaue Stelle. Zum Scrollen neben die Punkte tippen.</div>
<script>
const cv=document.getElementById("c"),ctx=cv.getContext("2d");
let A=null,P={},img=new Image(),IW=1,IH=1,cw=1,ch=1,f=1,drag=null,ver=null,ready=false,showL=true,showP=true,showN=false;
function send(t,d){window.parent.postMessage(Object.assign({isStreamlitMessage:true,type:t},d||{}),"*");}
function setH(){send("streamlit:setFrameHeight",{height:Math.ceil(document.body.scrollHeight)+6});}
function u(){return cw/cv.getBoundingClientRect().width;}
function pt(n){const q=P[n];return q?[q[0]*f,q[1]*f]:null;}
function render(args){A=args;if(ver!==args.version||!ready){P=JSON.parse(JSON.stringify(args.points));ver=args.version;}
 if(img.getAttribute("data-k")!==String(args.image.length)){img=new Image();img.setAttribute("data-k",String(args.image.length));img.onload=init;img.src=args.image;}else{init();}}
function init(){IW=A.size[0];IH=A.size[1];cw=Math.min(IW,1000);f=cw/IW;ch=Math.round(IH*f);cv.width=cw;cv.height=ch;ready=true;draw();setTimeout(setH,60);}
function draw(){const s=u();ctx.clearRect(0,0,cw,ch);ctx.drawImage(img,0,0,cw,ch);
 if(showL){for(const L of A.lines){ctx.strokeStyle=L.c;ctx.lineWidth=(L.w||1.5)*s;ctx.setLineDash(L.d?[8*s,6*s]:[]);ctx.beginPath();
  if(L.k==="h"){const a=pt(L.p);if(!a)continue;ctx.moveTo(0,a[1]);ctx.lineTo(cw,a[1]);}
  else{const ps=L.p.map(pt);if(ps.some(x=>!x))continue;ctx.moveTo(ps[0][0],ps[0][1]);for(let i=1;i<ps.length;i++)ctx.lineTo(ps[i][0],ps[i][1]);}
  ctx.stroke();}ctx.setLineDash([]);}
 if(showP){for(const n in P){const a=pt(n);ctx.beginPath();ctx.arc(a[0],a[1],(n===drag?6:4)*s,0,6.283);ctx.fillStyle=A.groups[n]||"#fff";ctx.fill();ctx.lineWidth=1.2*s;ctx.strokeStyle="#000";ctx.stroke();
  if(showN||n===drag){const t=A.labels[n]||n;ctx.font=(12*s)+"px sans-serif";ctx.lineWidth=3*s;ctx.strokeStyle="#000";ctx.fillStyle="#fff";ctx.strokeText(t,a[0]+8*s,a[1]-8*s);ctx.fillText(t,a[0]+8*s,a[1]-8*s);}}}
 if(drag)loupe(s);}
function loupe(s){const a=pt(drag),R=58*s,Z=3;let cx=a[0],cy=a[1]-R-40*s;if(cy-R<0)cy=a[1]+R+40*s;cx=Math.min(Math.max(cx,R),cw-R);
 ctx.save();ctx.beginPath();ctx.arc(cx,cy,R,0,6.283);ctx.clip();const sw=2*R/Z;
 ctx.drawImage(img,(a[0]-sw/2)/f,(a[1]-sw/2)/f,sw/f,sw/f,cx-R,cy-R,2*R,2*R);ctx.restore();
 ctx.beginPath();ctx.arc(cx,cy,R,0,6.283);ctx.lineWidth=2.5*s;ctx.strokeStyle="#6c5ce7";ctx.stroke();
 ctx.lineWidth=1*s;ctx.strokeStyle="#00e5ff";ctx.beginPath();ctx.moveTo(cx-10*s,cy);ctx.lineTo(cx+10*s,cy);ctx.moveTo(cx,cy-10*s);ctx.lineTo(cx,cy+10*s);ctx.stroke();}
function pos(e){const r=cv.getBoundingClientRect();const t=(e.touches&&e.touches[0])||(e.changedTouches&&e.changedTouches[0])||e;return [(t.clientX-r.left)/r.width*IW,(t.clientY-r.top)/r.height*IH];}
function down(e){if(!ready)return;const p=pos(e);let best=null,bd=1e9;const R=28*u()/f;
 for(const n in P){const d=Math.hypot(P[n][0]-p[0],P[n][1]-p[1]);if(d<R&&d<bd){bd=d;best=n;}}
 if(best){drag=best;e.preventDefault();draw();}}
function move(e){if(!drag)return;e.preventDefault();const p=pos(e);P[drag]=[Math.min(Math.max(p[0],0),IW),Math.min(Math.max(p[1],0),IH)];draw();}
function up(){if(!drag)return;drag=null;draw();send("streamlit:setComponentValue",{value:{points:P},dataType:"json"});}
cv.addEventListener("touchstart",down,{passive:false});cv.addEventListener("touchmove",move,{passive:false});
cv.addEventListener("touchend",up);cv.addEventListener("touchcancel",up);
cv.addEventListener("mousedown",down);window.addEventListener("mousemove",move);window.addEventListener("mouseup",up);
function tog(id,fn){const b=document.getElementById(id);b.onclick=()=>{b.classList.toggle("on");fn(b.classList.contains("on"));draw();};}
tog("bl",v=>showL=v);tog("bp",v=>showP=v);tog("bn",v=>showN=v);
window.addEventListener("resize",()=>{if(ready){draw();setH();}});
window.addEventListener("message",e=>{if(e.data&&e.data.type==="streamlit:render")render(e.data.args);});
send("streamlit:componentReady",{apiVersion:1});
</script></body></html>"""

_dir = Path(tempfile.gettempdir()) / "faceinsight_editor_v2"
_dir.mkdir(exist_ok=True)
(_dir / "index.html").write_text(EDITOR_HTML, encoding="utf-8")
editor = components.declare_component("fi_editor_v2", path=str(_dir))

# ───────────────────────── Punkte & Linien ─────────────────────────
FRONT_MAP = {"glabella": 9, "subnasale": 2, "pronasale": 1, "menton": 152, "lip_top": 0, "lip_bottom": 17,
             "zyg_l": 234, "zyg_r": 454, "gon_l": 58, "gon_r": 288, "eye_in_l": 133, "eye_in_r": 362,
             "eye_out_l": 33, "eye_out_r": 263, "brow_head_l": 107, "brow_head_r": 336, "brow_peak_l": 105,
             "brow_peak_r": 334, "brow_tail_l": 70, "brow_tail_r": 300, "alar_l": 129, "alar_r": 358,
             "mouth_l": 61, "mouth_r": 291}
TPL_FRONT = {"trichion": (.5, .18), "glabella": (.5, .33), "subnasale": (.5, .52), "pronasale": (.5, .49),
             "stomion": (.5, .585), "lip_top": (.5, .565), "lip_bottom": (.5, .61), "menton": (.5, .72),
             "zyg_l": (.28, .42), "zyg_r": (.72, .42), "gon_l": (.33, .64), "gon_r": (.67, .64),
             "eye_in_l": (.45, .38), "eye_in_r": (.55, .38), "eye_out_l": (.36, .375), "eye_out_r": (.64, .375),
             "pupil_l": (.405, .38), "pupil_r": (.595, .38), "brow_head_l": (.45, .33), "brow_head_r": (.55, .33),
             "brow_peak_l": (.40, .315), "brow_peak_r": (.60, .315), "brow_tail_l": (.34, .33), "brow_tail_r": (.66, .33),
             "alar_l": (.46, .50), "alar_r": (.54, .50), "mouth_l": (.44, .585), "mouth_r": (.56, .585)}
TPL_SIDE = {"trichion_s": (.55, .14), "glabella_s": (.60, .30), "nasion_s": (.59, .34), "pronasale_s": (.70, .46),
            "subnasale_s": (.62, .52), "lip_sup_s": (.63, .56), "lip_inf_s": (.62, .60), "pogonion_s": (.60, .68),
            "menton_s": (.56, .72), "gonion_s": (.38, .64), "tragus_s": (.36, .45)}
LABELS = {"trichion": "Trichion (Haaransatz)", "glabella": "Glabella", "subnasale": "Subnasale", "pronasale": "Nasenspitze",
          "stomion": "Stomion (Mundspalte)", "lip_top": "Oberlippe oben", "lip_bottom": "Unterlippe unten", "menton": "Menton (Kinn)",
          "zyg_l": "Zygion links", "zyg_r": "Zygion rechts", "gon_l": "Gonion links", "gon_r": "Gonion rechts",
          "eye_in_l": "Augenwinkel innen L", "eye_in_r": "Augenwinkel innen R", "eye_out_l": "Augenwinkel außen L",
          "eye_out_r": "Augenwinkel außen R", "pupil_l": "Pupille L", "pupil_r": "Pupille R",
          "brow_head_l": "Braue Anfang L", "brow_head_r": "Braue Anfang R", "brow_peak_l": "Braue Peak L", "brow_peak_r": "Braue Peak R",
          "brow_tail_l": "Braue Ende L", "brow_tail_r": "Braue Ende R", "alar_l": "Nasenflügel L", "alar_r": "Nasenflügel R",
          "mouth_l": "Mundwinkel L", "mouth_r": "Mundwinkel R", "trichion_s": "Haaransatz", "glabella_s": "Glabella",
          "nasion_s": "Nasion", "pronasale_s": "Nasenspitze", "subnasale_s": "Subnasale", "lip_sup_s": "Oberlippe",
          "lip_inf_s": "Unterlippe", "pogonion_s": "Pogonion (Kinnspitze)", "menton_s": "Menton", "gonion_s": "Gonion (Kieferwinkel)",
          "tragus_s": "Tragus (Ohr)"}
def gcolor(n):
    if n.startswith(("eye", "pupil")): return "#00e5ff"
    if n.startswith("brow"): return "#ff9ff3"
    if n.startswith(("zyg", "gon")): return "#55efc4"
    if n.startswith(("mouth", "lip", "stomion")): return "#ff7675"
    if n.startswith(("alar", "pronasale", "subnasale", "nasion")): return "#ffeaa7"
    return "#a29bfe"
LINES_FRONT = ([{"k": "h", "p": n, "c": "#00d4ff", "d": 1, "w": 1.2} for n in ("trichion", "glabella", "subnasale", "menton")] + [
    {"k": "l", "p": ["pupil_l", "pupil_r"], "c": "#ffeaa7"}, {"k": "l", "p": ["eye_out_l", "eye_in_l"], "c": "#fdcb6e", "w": 2.2},
    {"k": "l", "p": ["eye_in_r", "eye_out_r"], "c": "#fdcb6e", "w": 2.2},
    {"k": "l", "p": ["brow_head_l", "brow_peak_l", "brow_tail_l"], "c": "#ff9ff3"}, {"k": "l", "p": ["brow_head_r", "brow_peak_r", "brow_tail_r"], "c": "#ff9ff3"},
    {"k": "l", "p": ["zyg_l", "zyg_r"], "c": "#55efc4", "d": 1}, {"k": "l", "p": ["gon_l", "gon_r"], "c": "#55efc4", "d": 1},
    {"k": "l", "p": ["zyg_l", "gon_l", "menton", "gon_r", "zyg_r"], "c": "#a29bfe"},
    {"k": "l", "p": ["alar_l", "alar_r"], "c": "#fff"}, {"k": "l", "p": ["mouth_l", "mouth_r"], "c": "#ff7675"},
    {"k": "l", "p": ["trichion", "glabella", "subnasale", "stomion", "menton"], "c": "#fff", "d": 1, "w": 1}])
LINES_SIDE = [{"k": "l", "p": ["trichion_s", "glabella_s", "nasion_s", "pronasale_s", "subnasale_s", "lip_sup_s", "lip_inf_s", "pogonion_s", "menton_s"], "c": "#a29bfe"},
              {"k": "l", "p": ["glabella_s", "subnasale_s", "pogonion_s"], "c": "#00d4ff", "d": 1},
              {"k": "l", "p": ["pronasale_s", "subnasale_s", "lip_sup_s"], "c": "#ffeaa7"},
              {"k": "l", "p": ["glabella_s", "nasion_s", "pronasale_s"], "c": "#ff9ff3"},
              {"k": "l", "p": ["tragus_s", "gonion_s", "menton_s"], "c": "#55efc4", "w": 2}]

# ───────────────────────── Bild & Erkennung ─────────────────────────
def load_image(data: bytes, max_side=900) -> Image.Image:
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")  # EXIF/GPS wird verworfen
    im.thumbnail((max_side, max_side))
    return im

def data_url(im: Image.Image) -> str:
    b = io.BytesIO(); im.save(b, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()

def mesh(im: Image.Image):
    try:
        import mediapipe as mp
        arr = np.array(im); h, w = arr.shape[:2]
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=2, refine_landmarks=True, min_detection_confidence=0.5) as m:
            res = m.process(arr)
        if not res.multi_face_landmarks: return None
        if len(res.multi_face_landmarks) > 1: return "multi"
        return np.array([[l.x * w, l.y * h] for l in res.multi_face_landmarks[0].landmark])
    except Exception:
        return None

def front_points(im):
    m = mesh(im)
    if not isinstance(m, np.ndarray):
        w, h = im.size
        return {k: [v[0] * w, v[1] * h] for k, v in TPL_FRONT.items()}, False, m
    P = {k: m[i].tolist() for k, i in FRONT_MAP.items()}
    P["stomion"] = ((m[13] + m[14]) / 2).tolist()
    P["trichion"] = (m[10] - 0.06 * (m[152] - m[10])).tolist()
    if len(m) >= 478: P["pupil_l"], P["pupil_r"] = m[468].tolist(), m[473].tolist()
    else:
        P["pupil_l"] = ((m[133] + m[33]) / 2).tolist(); P["pupil_r"] = ((m[362] + m[263]) / 2).tolist()
    return P, True, m

def side_points(im, facing):
    w, h = im.size
    m = mesh(im)
    if isinstance(m, np.ndarray):
        yaw = abs(m[1][0] - m[234][0]); yaw2 = abs(m[454][0] - m[1][0]); ratio = min(yaw, yaw2) / max(yaw, yaw2, 1e-6)
        if ratio < 0.6:
            right = m[1][0] > (m[234][0] + m[454][0]) / 2
            ear, gon = (234, 172) if right else (454, 397)
            P = {"trichion_s": (m[10] - 0.06 * (m[152] - m[10])).tolist(), "glabella_s": m[9].tolist(), "nasion_s": m[168].tolist(),
                 "pronasale_s": m[1].tolist(), "subnasale_s": m[2].tolist(), "lip_sup_s": m[0].tolist(), "lip_inf_s": m[17].tolist(),
                 "pogonion_s": m[175].tolist(), "menton_s": m[152].tolist(), "gonion_s": m[gon].tolist(), "tragus_s": m[ear].tolist()}
            return P, True, ("rechts" if right else "links")
    P = {k: [(v[0] if facing == "rechts" else 1 - v[0]) * w, v[1] * h] for k, v in TPL_SIDE.items()}
    return P, False, facing

def photo_quality(im, P):
    import cv2
    g = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY)
    sharp, bright = cv2.Laplacian(g, cv2.CV_64F).var(), float(g.mean())
    zw = abs(P["zyg_r"][0] - P["zyg_l"][0]); sc, issues = 1.0, []
    dl, dr = abs(P["pronasale"][0] - P["zyg_l"][0]), abs(P["zyg_r"][0] - P["pronasale"][0]); yaw = min(dl, dr) / max(dl, dr, 1e-6)
    pl, pr = np.array(P["pupil_l"]), np.array(P["pupil_r"]); roll = math.degrees(math.atan2(pr[1] - pl[1], pr[0] - pl[0]))
    if sharp < 60: sc -= .25; issues.append("Foto wirkt unscharf.")
    if not 70 <= bright <= 190: sc -= .15; issues.append("Belichtung zu dunkel oder zu hell.")
    if zw < .25 * im.size[0]: sc -= .15; issues.append("Gesicht ist im Bild recht klein.")
    if yaw < .85: sc -= .30; issues.append("Kopf nicht ganz frontal – Breiten- und Symmetriewerte werden verfälscht.")
    if abs(roll) > 5: sc -= .05; issues.append(f"Kopf leicht geneigt ({roll:.1f}°) – wird rechnerisch ausgeglichen.")
    return max(sc, 0.0), issues

# ───────────────────────── Messung ─────────────────────────
def dist(a, b): return float(np.linalg.norm(a - b))
def ang(a, v, b):
    x, y = a - v, b - v
    return math.degrees(math.acos(np.clip(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9), -1, 1)))

def leveled(P):
    A = {k: np.array(v, float) for k, v in P.items()}
    if "pupil_l" in A:
        d = A["pupil_r"] - A["pupil_l"]; th = -math.atan2(d[1], d[0]); c = np.mean(list(A.values()), axis=0)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        A = {k: (R @ (v - c)) + c for k, v in A.items()}
    return A

# key, Label, Einheit, Bereich m, Bereich w, Toleranz, Gewicht, Erklärung
SPECS = [
 ("canthal", "Canthal Tilt", "°", (3, 8), (3, 9), 6, 1.2, "Winkel Augeninnen- zu -außenwinkel. Positiv = Außenwinkel höher („Hunter Eyes“-Richtung)."),
 ("fwhr", "FWHR", "", (1.78, 2.1), (1.65, 2.0), .45, 1.2, "Jochbeinbreite zu Oberge­sichtshöhe (Braue–Oberlippe)."),
 ("thirds", "Gesichtsdrittel", "pp", (0, 3.5), (0, 3.5), 8, 1.0, "Größte Abweichung eines Drittels von 33,3 % (Haaransatz–Glabella–Nasenbasis–Kinn)."),
 ("lower_third", "Oberlippe : Kinn", "", (.42, .58), (.42, .58), .2, .8, "Nasenbasis–Mundspalte geteilt durch Mundspalte–Kinn (Ziel ca. 1:2)."),
 ("eye_spacing", "Augenabstand", "", (.95, 1.12), (.95, 1.12), .3, .8, "Innerer Augenabstand geteilt durch Augenbreite (Ziel ca. 1)."),
 ("nose_width", "Nasenbreite", "", (.95, 1.2), (.9, 1.15), .35, .8, "Nasenflügelbreite geteilt durch inneren Augenabstand."),
 ("mouth", "Mund : Nase", "", (1.3, 1.75), (1.3, 1.8), .5, .6, "Mundbreite geteilt durch Nasenflügelbreite."),
 ("jaw", "Kiefer : Wangen", "", (.80, .95), (.74, .88), .2, 1.2, "Kieferwinkel-Breite geteilt durch Jochbeinbreite (Bigonial/Bizygomatic)."),
 ("face_index", "Gesichtsindex", "", (1.3, 1.55), (1.3, 1.55), .35, .8, "Haaransatz–Kinn geteilt durch Jochbeinbreite."),
 ("symmetry", "Symmetrie", "%", (0, 2.5), (0, 2.5), 6, 1.0, "Mittlerer Links-rechts-Unterschied zur Mittellinie in % der Gesichtsbreite."),
 ("lips", "Lippenverhältnis", "", (.5, .8), (.5, .8), .3, .6, "Ober- zu Unterlippenhöhe (Ziel ca. 1 : 1,6)."),
]
SIDE_SPECS = [
 ("convexity", "Gesichtskonvexität", "°", (163, 176), (163, 176), 12, 1.0, "Winkel Glabella–Subnasale–Pogonion (Profilgerade)."),
 ("nasolabial", "Nasolabialwinkel", "°", (88, 105), (95, 115), 20, .8, "Winkel Nasenspitze–Subnasale–Oberlippe."),
 ("nasofrontal", "Nasofrontalwinkel", "°", (115, 135), (115, 135), 20, .6, "Winkel Glabella–Nasion–Nasenspitze."),
 ("gonial", "Gonial Angle", "°", (115, 130), (115, 132), 15, 1.0, "Kieferwinkel Tragus–Gonion–Menton (2D-Näherung)."),
]

def front_values(P):
    A = leveled(P); y = lambda n: A[n][1]
    zyg = dist(A["zyg_l"], A["zyg_r"]); ic = dist(A["eye_in_l"], A["eye_in_r"])
    ew = (dist(A["eye_in_l"], A["eye_out_l"]) + dist(A["eye_in_r"], A["eye_out_r"])) / 2
    tilt = np.mean([math.degrees(math.atan2(A[f"eye_in_{s}"][1] - A[f"eye_out_{s}"][1], abs(A[f"eye_out_{s}"][0] - A[f"eye_in_{s}"][0]))) for s in "lr"])
    brow = (y("brow_head_l") + y("brow_head_r")) / 2
    th = [y("glabella") - y("trichion"), y("subnasale") - y("glabella"), y("menton") - y("subnasale")]
    fr = [100 * t / sum(th) for t in th]; i = int(np.argmax([abs(f - 33.3) for f in fr]))
    n = (A["menton"] - A["glabella"]); n = n / np.linalg.norm(n); nn = np.array([-n[1], n[0]])
    pairs = ["pupil", "eye_in", "eye_out", "brow_peak", "brow_tail", "alar", "mouth", "zyg", "gon"]
    asym = 100 * np.mean([abs(abs(np.dot(A[p + "_l"] - A["glabella"], nn)) - abs(np.dot(A[p + "_r"] - A["glabella"], nn))) for p in pairs]) / zyg
    v = {"canthal": tilt, "fwhr": zyg / max(y("lip_top") - brow, 1e-6), "thirds": abs(fr[i] - 33.3),
         "lower_third": (y("stomion") - y("subnasale")) / max(y("menton") - y("stomion"), 1e-6),
         "eye_spacing": ic / ew, "nose_width": dist(A["alar_l"], A["alar_r"]) / ic,
         "mouth": dist(A["mouth_l"], A["mouth_r"]) / dist(A["alar_l"], A["alar_r"]), "jaw": dist(A["gon_l"], A["gon_r"]) / zyg,
         "face_index": (y("menton") - y("trichion")) / zyg, "symmetry": asym,
         "lips": (y("stomion") - y("lip_top")) / max(y("lip_bottom") - y("stomion"), 1e-6)}
    return v, f"{['upper', 'mid', 'lower'][i]}_{'long' if fr[i] > 33.3 else 'short'}", fr

def side_values(P):
    A = {k: np.array(v, float) for k, v in P.items()}
    return {"convexity": ang(A["glabella_s"], A["subnasale_s"], A["pogonion_s"]), "nasolabial": ang(A["pronasale_s"], A["subnasale_s"], A["lip_sup_s"]),
            "nasofrontal": ang(A["glabella_s"], A["nasion_s"], A["pronasale_s"]), "gonial": ang(A["tragus_s"], A["gonion_s"], A["menton_s"])}

def score_feats(specs, vals, gender, tdir=None):
    out = []
    for key, label, unit, rm, rf, tol, w, expl in specs:
        lo, hi = rm if gender == "m" else rf; v = float(vals[key])
        sc = 1.0 if lo <= v <= hi else max(0.0, 1 - (lo - v if v < lo else v - hi) / tol)
        d = "ok" if sc >= 1 else ("low" if v < lo else "high")
        if key == "thirds": d = tdir if sc < 1 else "ok"
        out.append(dict(key=key, label=label, unit=unit, v=v, lo=lo, hi=hi, w=w, score=sc, dir=d, expl=expl))
    return out

TIERS = [(0, 1.5, "Sub-Human"), (1.5, 3, "Sub3"), (3, 4, "Sub5"), (4, 5, "LTN"), (5, 6, "MTN"), (6, 7, "HTN"), (7, 8, "Chadlite"), (8, 9, "Chad"), (9, 10, "PSL-God")]
def tier(v): return next(n for a, b, n in TIERS if a <= v < b)
def rate(feats, q, side_used):
    raw = sum(f["w"] * f["score"] for f in feats) / sum(f["w"] for f in feats)
    val = min(max(1.5 + 7.9 * raw ** 1.9, 2.5), 9.4)  # Untergrenze 2,5: "Sub-Human" wird nie vergeben; 10/10 existiert nicht
    unc = 0.5 + 1.2 * (1 - q) + (0 if side_used else 0.3)
    return val, max(2.5, val - unc), min(9.4, val + unc)

# ───────────────────────── Tipps ─────────────────────────
TIPS = {
 "canthal_low": (["Brauen sauber formen, Brauenende nicht hängen lassen (Barber/Brow-Profi)", "Schlaf, weniger Salz, Allergien behandeln – Schwellungen lassen die Augenpartie müder wirken", "Fotos: Kamera auf Augenhöhe, Kinn leicht senken"], ["Lidwinkel-OP (Kanthopexie/Kanthoplastik): nur nach ausführlicher Beratung bei Fachärzt:innen für Plastische/Oculoplastische Chirurgie"]),
 "fwhr_low": (["Frisur mit Seitenvolumen, Bartform, die Wangen betont", "Gesicht nicht zu stark „abhungern“ – sehr schmale Gesichter wirken noch schmaler", "Nacken-/Schultertraining lässt den Kopf proportional breiter wirken"], ["Jochbein-/Wangen-Filler (temporär, nur ärztlich)"]),
 "fwhr_high": (["Frisur mit etwas Höhe am Oberkopf", "Brauen leicht höher und gerader formen"], []),
 "thirds_upper_long": (["Pony oder Seitenscheitel verkürzt die Stirn optisch"], ["Haaransatz/Haarausfall: Beratung bei Hautarzt/Haarspezialist:in (Medikamente nur ärztlich, Transplantation als OP)"]),
 "thirds_upper_short": (["Haare aus der Stirn, etwas Höhe nach oben stylen"], []),
 "thirds_mid_long": (["Pony und kräftigere Brauen verkürzen die Mitte optisch"], []),
 "thirds_mid_short": (["Brauen/Frisur so stylen, dass die Mitte nicht gestaucht wirkt"], []),
 "thirds_lower_long": (["Bart am Kinn eher kurz halten", "Kopf-/Körperhaltung prüfen (Kopfvorhaltung streckt das Untergesicht)"], ["Erst kieferorthopädische Beurteilung, bevor an Kinn-OP gedacht wird"]),
 "thirds_lower_short": (["Bart am Kinn etwas länger lassen, um Länge aufzubauen", "Zahnstellung/Biss beim Zahnarzt prüfen"], ["Kinn-Filler (temporär) oder Genioplastik (OP) – nur nach ärztlicher Analyse"]),
 "lower_third_low": (["Kinnpartie wirkt lang: Bartlänge unten kürzen, Kinnbart nicht verlängern"], ["Kieferorthopädische Abklärung (Biss/Kieferlage)"]),
 "lower_third_high": (["Kinnpartie wirkt kurz: Bart am Kinn betonen, Kinnlinie sauber freirasieren"], ["Kinn-Filler (temporär) oder Genioplastik (OP) – ärztliche Beratung"]),
 "eye_spacing_high": (["Brauen etwas näher zur Mitte formen", "Dunklere Brillenfassungen mit Betonung der Mitte"], []),
 "eye_spacing_low": (["Brauen nicht zu stark zur Mitte ziehen, Abstand zwischen den Brauen lassen"], []),
 "nose_width_high": (["Bart/Frisur ausbalancieren; Brillenfassung mit kräftiger Oberkante lenkt ab"], ["Nasenflügel-Plastik/Rhinoplastik: nur nach ausführlicher fachärztlicher Beratung"]),
 "jaw_low": (["Körperfett moderat senken – die Kieferlinie wird sichtbarer", "Bartform, die den Kieferwinkel betont (sauber freirasierte Linie)", "Kauen/„Mewing“: Evidenz schwach – kein Ersatz, höchstens Haltungsbewusstsein"], ["Kieferwinkel-/Kinn-Filler (temporär) oder Implantate (OP) – nur nach ärztlicher Beratung"]),
 "jaw_high": (["Frisur mit Höhe, Bart nicht zusätzlich verbreitern"], ["Masseter-Botox (ärztlich, temporär) – nur wenn es dich wirklich stört"]),
 "face_index_high": (["Seitliches Volumen in der Frisur, Bart eher kürzer"], []),
 "face_index_low": (["Frisur mit Höhe, Bart am Kinn etwas länger"], []),
 "symmetry_high": (["Kopfhaltung bei Fotos neutral, Licht von vorn", "Scheitel/Brillen so wählen, dass Unterschiede weniger auffallen", "Kauseite abwechseln, Schlaf- und Sitzhaltung prüfen"], ["Bei Biss-/Kieferproblemen: kieferorthopädische Untersuchung"]),
 "lips_low": (["Lippenpflege (Peeling + Balsam), Lippenkontur durch Pflege statt Make-up"], ["Lippen-Filler (temporär, nur Fachärzt:innen)"]),
 "lips_high": (["Lippenpflege; Ober- und Unterlippe gleichmäßig pflegen"], []),
 "convexity_low": (["Kopf- und Körperhaltung (Kopfvorhaltung verstärkt „zurückliegendes Kinn“)", "Bartform mit Kinnbetonung"], ["Kieferorthopädische/kieferchirurgische Beurteilung, Kinn-Filler als temporäre Option"]),
 "convexity_high": (["Bartform ausgleichend, Profilfotos mit gerader Kopfhaltung"], ["Kieferorthopädische Abklärung"]),
 "nasolabial_low": (["Nasenspitze nicht durch Kopfhaltung nach unten ‚hängen‘ lassen – gerade Kopfhaltung"], ["Rhinoplastik nur nach ausführlicher Beratung"]),
 "nasolabial_high": (["Frisur/Bart ausgleichend – Profil nicht durch Kopfneigung verfälschen"], ["Rhinoplastik nur nach ausführlicher Beratung"]),
 "gonial_high": (["Körperfett moderat senken", "Bartform, die den Kieferwinkel klar zeichnet"], ["Kieferwinkel-Implantate/Filler: nur nach ärztlicher Beratung"]),
 "gonial_low": (["Bart nicht zu voll am Kieferwinkel"], []),
}
UNIVERSAL_SOFT = [("Sonnenschutz", "Täglich LSF 30+ im Gesicht – die am besten belegte Anti-Aging-Maßnahme."), ("Hautroutine", "Mild reinigen, Feuchtigkeitspflege; Retinoide langsam einführen. Bei starker Akne: Hautärzt:in."),
    ("Schlaf & Wasser", "7–9 Stunden Schlaf und genug Flüssigkeit verbessern Hautbild und Augenpartie spürbar."), ("Haarschnitt & Brauen", "Ein guter Haarschnitt passend zur Gesichtsform bringt oft mehr als jede Proportion."),
    ("Zähne", "Zahnreinigung und ggf. professionelle Aufhellung beim Zahnarzt."), ("Fitness & Haltung", "Moderater Körperfettanteil, Krafttraining, aufrechte Haltung – wirken auf Gesicht, Hals und Gesamteindruck."),
    ("Foto-Tricks", "Gleiche Brennweite/Licht, Kamera auf Augenhöhe – Vorher-Nachher-Vergleiche nur so aussagekräftig.")]
FINGER_WEG = ["„Bonesmashing“ und Selbst-Verletzung des Gesichts – formt keine Knochen, kann dauerhaft schaden", "Steroide, SARMs, Peptide/Hormone ohne ärztliche Kontrolle", "Extreme Crash-Diäten („Starvemaxxing“)", "DIY-Spritzen/Filler, Billig-OP im Ausland ohne Nachsorge"]
GLOSSAR = {"PSL": "Community-Skala (Forenkultur) für Attraktivität – keine wissenschaftliche Skala.", "Softmaxxing": "Nicht-invasives Optimieren: Pflege, Haare, Fitness, Style.",
    "Hardmaxxing": "Invasive Eingriffe: OPs, Filler, verschreibungspflichtige Mittel – nur ärztlich, mit Risiken.", "Canthal Tilt": "Neigung der Augenachse; positiv = Außenwinkel höher.",
    "FWHR": "Facial Width-to-Height Ratio: Jochbeinbreite zu Obergesichtshöhe.", "Gonial Angle": "Kieferwinkel; schärfer wirkt definierter.", "Mewing": "Zungenhaltung; wissenschaftlich nicht belegt.",
    "Ascend / Glow-up": "Sichtbare Verbesserung durch Looksmaxxing.", "Mogging": "Jemanden optisch ‚überstrahlen‘ (Slang)."}

# ───────────────────────── UI-Helfer ─────────────────────────
def rating_card(val, lo, hi, t):
    lad = "".join(f'<div class="{"on" if n == t else ""}"><span>{n}</span><span>{a:g}–{b:g}</span></div>' for a, b, n in reversed(TIERS))
    st.markdown(f'<div class="card"><div class="muted">Dein Proportions-Rating</div><div><span class="big">{val:.1f}</span><span style="font-size:1.6rem;color:#9aa0c3"> / 10</span><span class="badge">{t}</span></div>'
                f'<div class="muted" style="margin:6px 0 12px">Wahrscheinliche Spanne {lo:.1f}–{hi:.1f} · 10/10 gibt es nicht („True Adam“ existiert nicht)</div><div class="ladder">{lad}</div></div>', unsafe_allow_html=True)

def feat_rows(feats):
    h = ""
    for f in feats:
        c = "#55efc4" if f["score"] >= .75 else "#fdcb6e" if f["score"] >= .4 else "#ff7675"
        h += (f'<div class="row"><div class="t"><b>{f["label"]}</b><span>{f["v"]:.2f}{f["unit"]} <span class="muted">Ziel {f["lo"]:g}–{f["hi"]:g}</span></span></div>'
              f'<div class="bar"><i style="width:{int(f["score"] * 100)}%;background:{c}"></i></div></div>')
    st.markdown(h, unsafe_allow_html=True)

def edit_block(kind, im, lines, title):
    S = st.session_state; pts = S[f"pts_{kind}"]; ver = S[f"ver_{kind}"]
    st.markdown(f"**{title}**")
    res = editor(image=data_url(im), points=pts, size=list(im.size), labels=LABELS, groups={n: gcolor(n) for n in pts},
                 lines=lines, version=ver, key=f"ed_{kind}_{ver}", default=None)
    if res and res.get("points"): S[f"pts_{kind}"] = res["points"]
    if st.button("Punkte zurücksetzen", key=f"reset_{kind}"):
        S[f"pts_{kind}"] = S[f"init_{kind}"]; S[f"ver_{kind}"] += 1; st.rerun()

# ───────────────────────── App ─────────────────────────
S = st.session_state
st.markdown('<div class="hero"><h1>🔍 FaceInsight</h1><p>Proportions-Analyse mit Looksmaxxing-Rating · transparent & ehrlich</p></div>', unsafe_allow_html=True)

with st.container():
    c1, c2 = st.columns(2)
    age = c1.number_input("Alter", 8, 100, 25)
    gender = c2.selectbox("Referenzbereich", ["Männlich", "Weiblich"])
    adult = age >= 18
    consent = st.checkbox("Ich stimme zu, dass meine Fotos nur im Arbeitsspeicher verarbeitet und nicht gespeichert werden. (Unter 18: Eltern/Erziehungsberechtigte sind einverstanden.)")
    if not adult: st.info("Jugendschutz-Modus: kein Rating, keine Tier-Einstufung, keine Hardmaxxing-Infos – nur neutrale Messung, Pflege- und Style-Tipps.")

u1, u2 = st.columns(2)
ff = u1.file_uploader("① Frontalfoto", type=["jpg", "jpeg", "png"])
fs = u2.file_uploader("② Profilfoto (Seite)", type=["jpg", "jpeg", "png"])
for col, f_, cap in ((u1, ff, "Frontal"), (u2, fs, "Profil")):
    if f_: col.image(Image.open(io.BytesIO(f_.getvalue())).convert("RGB") if False else load_image(f_.getvalue(), 500), caption=cap, use_container_width=True)
st.caption("Tipp: Neutrale Mimik, Haare aus der Stirn, gutes Licht, nur eine Person im Bild.")

if st.button("🔍 Analyse starten", type="primary", disabled=not (ff and fs and consent), use_container_width=True):
    with st.spinner("KI erkennt Gesichtspunkte …"):
        imf, ims = load_image(ff.getvalue()), load_image(fs.getvalue())
        pf, auto_f, mf = front_points(imf)
        if mf == "multi": st.error("Im Frontalfoto sind mehrere Gesichter. Bitte ein Foto mit nur einer Person."); st.stop()
        ps, auto_s, facing = side_points(ims, "rechts")
        q, issues = photo_quality(imf, pf)
        S.update(done=True, imf=imf, ims=ims, auto_f=auto_f, auto_s=auto_s, facing=facing, q=q if auto_f else 0.3, issues=issues if auto_f else ["Gesicht nicht automatisch erkannt – Punkte bitte manuell setzen."],
                 pts_front=pf, init_front=pf, ver_front=0, pts_side=ps, init_side=ps, ver_side=0, ok_f=auto_f, ok_s=False)

if S.get("done"):
    imf, ims = S["imf"], S["ims"]; g = "m" if gender == "Männlich" else "f"
    tabs = st.tabs(["⭐ Rating", "📍 Punkte & Linien", "💡 Tipps", "ℹ️ Methodik"])
    with tabs[1]:
        st.caption("Die KI hat die Punkte gesetzt. Sitzt einer nicht genau (z. B. Haaransatz, Kieferwinkel), zieh ihn an die richtige Stelle – das Rating aktualisiert sich.")
        S["ok_f"] = st.checkbox("Frontal-Punkte geprüft / angepasst", value=S["ok_f"])
        edit_block("front", imf, LINES_FRONT, "Frontalansicht")
        st.divider()
        fac = st.radio("Blickrichtung im Profilfoto", ["rechts", "links"], horizontal=True, index=["rechts", "links"].index(S["facing"]))
        if fac != S["facing"] and not S["auto_s"]:
            ps, _, _ = side_points(ims, fac); S.update(facing=fac, pts_side=ps, init_side=ps); S["ver_side"] += 1; st.rerun()
        if not S["auto_s"]: st.warning("Profilpunkte sind nur Startpositionen – bitte alle Punkte auf das Gesicht ziehen.")
        S["ok_s"] = st.checkbox("Profil-Punkte geprüft (dann zählt das Profil im Rating)", value=S["ok_s"])
        edit_block("side", ims, LINES_SIDE, "Profilansicht")

    fv, tdir, fr = front_values(S["pts_front"]); feats = score_feats(SPECS, fv, g, tdir)
    side_used = S["ok_s"]
    allf = feats + (score_feats(SIDE_SPECS, side_values(S["pts_side"]), g) if side_used else [])
    val, lo, hi = rate(allf, S["q"], side_used)

    with tabs[0]:
        if not adult:
            st.markdown('<div class="card"><b>Kein Rating im Jugendschutz-Modus.</b><br><span class="muted">Gesichter sind keine Noten. Unten siehst du nur neutrale Messwerte.</span></div>', unsafe_allow_html=True)
            for f in feats: st.write(f'**{f["label"]}:** {f["v"]:.2f}{f["unit"]}')
        elif not S["ok_f"]:
            st.warning("Bitte zuerst im Tab „Punkte & Linien“ bestätigen, dass die Frontal-Punkte stimmen – erst dann zeige ich ein Rating.")
        else:
            rating_card(val, lo, hi, tier(val))
            st.markdown(f'<div class="warn">Ehrlich gemeint heißt hier: transparent. Das Rating ist eine Schätzung aus {len(allf)} Messwerten, <b>nicht</b> an echten Bewertungsdaten kalibriert. Haut, Haare, Mimik, Körper und Ausstrahlung fehlen. Fotoqualität: {S["q"]:.0%}.'
                        f'{"" if side_used else " Profil ist nicht eingerechnet (Spanne größer)."}</div>', unsafe_allow_html=True)
            for i in S["issues"]: st.caption("• " + i)
            s = sorted(allf, key=lambda f: -f["score"])
            st.markdown("**Stärken:** " + (", ".join(f["label"] for f in s if f["score"] >= .8)[:200] or "keine klaren"))
            st.markdown("**Schwächen:** " + (", ".join(f["label"] for f in s[::-1] if f["score"] < .6)[:200] or "keine klaren"))
            st.markdown("##### Aufschlüsselung"); feat_rows(allf)

    with tabs[2]:
        st.markdown("### 🟢 Softmaxxing")
        if adult and S["ok_f"]:
            todo = sorted([f for f in allf if f["score"] < .8 and f"{f['key']}_{f['dir']}" in TIPS], key=lambda f: -(f["w"] * (1 - f["score"])))[:6]
            st.caption("Sortiert nach größtem Hebel für DEIN Gesicht.")
            for f in todo:
                soft, _ = TIPS[f"{f['key']}_{f['dir']}"]
                with st.expander(f"{f['label']} · dein Wert {f['v']:.2f}{f['unit']} (Ziel {f['lo']:g}–{f['hi']:g})"):
                    for t in soft: st.markdown("- " + t)
            if not todo: st.success("Keine auffälligen Hebel – Fokus auf Pflege & Style.")
        for a, b in UNIVERSAL_SOFT: st.markdown(f"**{a}** – {b}")
        if adult and S["ok_f"]:
            st.markdown("### 🔴 Hardmaxxing (nur Information)")
            st.warning("Invasiv, teils irreversibel, mit Risiken. Kein Rat zur Behandlung – immer unabhängige Fachärzt:innen fragen, mehrere Meinungen einholen.")
            for f in todo:
                _, hard = TIPS[f"{f['key']}_{f['dir']}"]
                if hard:
                    with st.expander(f"{f['label']}"):
                        for t in hard: st.markdown("- " + t)
            st.markdown("**Finger weg:**"); [st.markdown("- " + t) for t in FINGER_WEG]
            st.caption("Wenn dich dein Aussehen stark belastet: Das ist behandelbar – sprich mit Hausärzt:in oder Psychotherapeut:in.")

    with tabs[3]:
        st.markdown("**So wird gerechnet:** 11 Frontal- (+ 4 Profil-)Maße werden mit Orientierungsbereichen aus Looksmaxxing-Praxis und Ästhetik-Literatur verglichen. Je näher am Bereich, desto mehr Punkte; gewichtet ergibt das das Rating.")
        st.markdown("**Skala:** Stufen und Grenzen folgen Community-Leitfäden (looksmax.org u. ä.): Sub5 ≤3,9 · LTN 4–4,9 · MTN 5–5,9 · HTN 6–6,9 · Chadlite 7–7,9 · Chad 8–8,9 · darüber „PSL-God“. Die App vergibt höchstens 9,4 und nie „Sub-Human“.")
        st.markdown("**Grenzen:** 2D-Fotos, Kamerawinkel und Mimik verfälschen Werte; Kieferwinkel und Haaransatz sind Schätzungen. Attraktivität ist kulturell, subjektiv und mehr als Proportionen.")
        for k, v in GLOSSAR.items(): st.markdown(f"**{k}:** {v}")
