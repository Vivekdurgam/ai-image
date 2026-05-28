import cv2, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from backend.app.services.fallback_analysis import FallbackAttributeAnalyzer
from backend.app.services.demographics import DemographicsAnalyzer

image = cv2.imread('test_images/img1_woman_curly.jpg')
if image is None:
    print("IMAGE NOT FOUND"); sys.exit(1)

fh, fw = image.shape[:2]
print(f"Image size: {fw}x{fh}")
f = FallbackAttributeAnalyzer()
d = DemographicsAnalyzer()

print(f"beard_prob: {f.facial_hair_probability(image):.4f}")
print(f"softness:   {d._facial_softness_score(image):.4f}")
print(f"beard(Man): {f.beard_style(image, gender='Man')}")

lower = image[int(fh*0.62):int(fh*0.93), int(fw*0.28):int(fw*0.72)]
feats = f._facial_hair_features(lower)
g = cv2.cvtColor(lower, cv2.COLOR_BGR2GRAY)
h_r, w_r = g.shape
td = float(np.mean(g[:h_r//3,:]<85))
bd = float(np.mean(g[2*h_r//3:,:]<85))
sl = g[:,:w_r//4]; sr = g[:,3*w_r//4:]
side_arr = np.concatenate([sl, sr], axis=1) if sl.size and sr.size else sl
sd = float(np.mean(side_arr<85))
cd = float(np.mean(g[:,w_r//4:3*w_r//4]<85))

print(f"\n=== LOWER REGION ===")
print(f"  hair_score={feats['hair_score']:.3f}  follicle={feats['follicle_pattern']}")
print(f"  top_dark={td:.3f}  bot_dark={bd:.3f}  side_dark={sd:.3f}  center_dark={cd:.3f}")
print(f"  top_vs_bot={td/max(bd,0.01):.3f}  side_vs_ctr={sd/max(cd,0.01):.3f}")
is_hair = (td/max(bd,0.01) > 0.65) or (sd/max(cd,0.01) > 0.88)
print(f"  is_hair_contamination={is_hair}")

lap_fine   = float(cv2.Laplacian(g, cv2.CV_64F, ksize=1).var())
lap_coarse = float(cv2.Laplacian(g, cv2.CV_64F, ksize=5).var())
print(f"  lap_fine={lap_fine:.1f}  fcr={lap_fine/max(lap_coarse,1):.2f}")

print("\nDONE")
