"""V18-A: widen the V15c COLOR round-2 student ensemble with more diverse members.

Same pseudo-labels (y_pseudo of v15_clean_r2_preds.pkl), same 4 contiguous-frame-block cross-fit folds and the same
trainer (Gemini v15_train_clean_r2.train_4fold_r2_model, imported unchanged; only its checkpoint folder is redirected
to artifacts_v18/) as the 4 existing students. New members use the locally cached backbones that differ from the
existing ones (fb_in22k ConvNeXt, in22k Swin, EfficientNet-B0, MobileNetV3) on the same two inputs (ctx crops, T_arc).
Output: artifacts_v18/v18_students_preds.pkl {"col_idx", "oof_<name>" (cross-fitted test COLOR scores), "specs"}.
python v18_color_students.py [name ...]   (default: all specs)"""
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G5 = HERE.parents[1] / "05_GitHub提交_V15c"
GEM = G5 / "程式" / "Gemini"
sys.path.insert(0, str(GEM)); sys.path.insert(0, str(GEM / "v15_hotspot"))
import v15_train_clean_r2 as r2  # noqa: E402

ART = HERE / "artifacts_v18"
ART.mkdir(exist_ok=True)
r2.ART15 = ART  # checkpoints -> artifacts_v18/v15_r2_<name>_fold<f>.pt (Gemini's artifacts_v15 is never written)
CNX, SWIN = "convnext_tiny.fb_in22k_ft_in1k", "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k"
EB0, MNV3 = "efficientnet_b0.ra_in1k", "mobilenetv3_large_100.ra_in1k"
# name, arch, input, size_hw, epochs, batch, lr, seed_base
SPECS = [
    ("ctx_cnx22", CNX, "ctx", (224, 160), 10, 48, 2.5e-4, 3100),
    ("ctx_swin22", SWIN, "ctx", (224, 224), 10, 48, 2.0e-4, 3200),
    ("ctx_eb0", EB0, "ctx", (224, 160), 10, 48, 5.0e-4, 3300),
    ("tarc_cnx22", CNX, "tarc", (192, 120), 8, 64, 2.5e-4, 3400),
    ("tarc_eb0", EB0, "tarc", (192, 120), 8, 64, 5.0e-4, 3500),
    ("ctx_mnv3", MNV3, "ctx", (224, 160), 10, 48, 6.0e-4, 3600),
]


def main():
    want = set(sys.argv[1:])
    st = pickle.load(open(GEM / "artifacts_v15/v15_clean_r2_preds.pkl", "rb"))
    X = {"ctx": np.load(HERE.parent / "B05-B29_BranchB_開發版/artifacts_b/ctx_crops_color.npy", mmap_mode="r"),  # b16 output
         "tarc": np.load(GEM / "artifacts_v7/v7_col_tarc_tensors.npy", mmap_mode="r")}
    out_p = ART / "v18_students_preds.pkl"
    out = pickle.load(open(out_p, "rb")) if out_p.exists() else {"col_idx": st["col_idx"], "specs": {}}
    for name, arch, inp, hw, ep, bs, lr, seed in SPECS:
        if want and name not in want:
            continue
        oof = r2.train_4fold_r2_model(name=name, arch=arch, X_u8=X[inp], y_pseudo=st["y_pseudo"], fold=st["fold"],
                                      size_hw=hw, epochs=ep, batch_size=bs, max_lr=lr, seed_base=seed)
        out[f"oof_{name}"] = oof
        out["specs"][name] = dict(arch=arch, input=inp, size_hw=hw)
        pos = st["y_pseudo"] == 1
        print(f"{name}: mean score on pseudo-pos {oof[pos].mean():.3f}, pseudo-neg {oof[st['y_pseudo'] == 0].mean():.3f}", flush=True)
        pickle.dump(out, open(out_p, "wb"))


if __name__ == "__main__":
    main()
