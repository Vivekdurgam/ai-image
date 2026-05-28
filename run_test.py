"""Direct pipeline test — no server needed. Run with:
    .venv/bin/python3 run_test.py
"""
import sys, os, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.app.services.fallback_analysis import FallbackAttributeAnalyzer
from backend.app.services.demographics import DemographicsAnalyzer

tests = [
    ("test_images/img1_woman_curly.jpg",      "Woman", "Curly Indian woman"),
    ("test_images/img2_man_short_black.jpg",  "Man",   "Man short hair"),
    ("test_images/img4_woman_saree_curly.jpg","Woman", "Woman saree curly"),
    ("test_images/img5_woman_wavy.jpg",       "Woman", "Woman wavy hair"),
]

f = FallbackAttributeAnalyzer()
d = DemographicsAnalyzer()

print("=== UNIT-LEVEL BEARD & SOFTNESS DIAGNOSTICS ===\n")
correct = 0
for path, expected_gender, label in tests:
    img = cv2.imread(path)
    if img is None:
        print(f"SKIP: {path}")
        continue
    fh, fw = img.shape[:2]

    beard_prob = f.facial_hair_probability(img)
    softness   = d._facial_softness_score(img)
    beard_man  = f.beard_style(img, gender="Man")
    beard_wom  = f.beard_style(img, gender="Woman")

    # Apply softness override (same logic as analysis_pipeline.py)
    effective_beard = beard_man
    if softness >= 0.52 and beard_prob < 0.30:
        effective_beard = "no beard"

    # Predict gender (simplified rule for unit test):
    # If beard is overridden to "no beard" and softness >= 0.52 → Woman
    pred_gender = "Man"
    if effective_beard == "no beard" and softness >= 0.52:
        pred_gender = "Woman"
    elif beard_prob < 0.14:
        pred_gender = "Woman"   # Very low beard prob → lean Woman

    ok = pred_gender.lower() == expected_gender.lower()
    if ok: correct += 1
    icon = "✅" if ok else "❌"

    print(f"{icon} [{label}]")
    print(f"   beard_prob={beard_prob:.3f}  softness={softness:.3f}")
    print(f"   beard_style(Man)={beard_man}  beard_style(Woman)={beard_wom}")
    print(f"   effective_beard={effective_beard}  predicted={pred_gender} (expected={expected_gender})")

    # Contamination check on lower region
    lower = img[int(fh*0.62):int(fh*0.93), int(fw*0.28):int(fw*0.72)]
    feats = f._facial_hair_features(lower)
    g = cv2.cvtColor(lower, cv2.COLOR_BGR2GRAY) if lower.size > 0 else np.array([])
    if g.size > 0:
        h_r, w_r = g.shape
        td = float(np.mean(g[:h_r//3,:]<85))
        bd = float(np.mean(g[2*h_r//3:,:]<85))
        sl = g[:,:w_r//4]; sr = g[:,3*w_r//4:]
        side = np.concatenate([sl,sr],axis=1) if sl.size and sr.size else sl
        sd = float(np.mean(side<85))
        cd = float(np.mean(g[:,w_r//4:3*w_r//4]<85))
        is_hair = (td/max(bd,0.01)>0.65) or (sd/max(cd,0.01)>0.88)
        print(f"   lower: score={feats['hair_score']:.3f} follicle={feats['follicle_pattern']} hair_contam={is_hair}")
        print(f"          top={td:.3f} bot={bd:.3f} side={sd:.3f} ctr={cd:.3f}")
    print()

print(f"=== SCORE: {correct}/{len(tests)} ({100*correct//len(tests)}%) ===")
