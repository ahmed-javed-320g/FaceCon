"""Export the data bundle for the demonstrator (app/index.html).

    python scripts/export_demo.py --config config/kg.yaml [--subjects 36] [--out app/data/demo.js]

Everything comes from the CORRECTED pipeline (Chapter 7 of the report):
  * cohort    the config's data.out_dir: outputs/kg (real 1000 Genomes genotypes,
              synthetic faces) for config/kg.yaml, outputs/real_match for real_match.yaml
  * features  screened SNPs, train-only (gpu/data.py, features="screen")
  * models    all eight: mean face, demographics (OLS), ridge on SNPs only,
              ridge on demographics + SNPs (two-stage, alpha on validation), and the
              four networks (MLP, Transformer, contrastive, diffusion), each trained as
              gpu/run_all.py trains its seed 0 (best-validation checkpoint). Every
              fit is checked against the recorded runs before anything is written.
  * mesh      decoded with the generator's basis AND identity scale, so the
              millimetres match the report
  * colour    HIrisPlex-S on the 41 marker genotypes (src/appearance/hirisplex.py);
              the legacy colour classifiers trained on synthetic labels are NOT used
  * results   recorded runs. For config/kg.yaml only the 1000 Genomes files:
              gpu/results_kg.json, gpu/controls_kg.json, gpu/controls_kg_hidden.json,
              gpu/rq6_rq7_kg.json, gpu/report_back_kg.json, gpu/build_report_kg.json

Nothing in the bundle is a statement about real faces; the page says so.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys

import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree
from sklearn.linear_model import LinearRegression, Ridge

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from gpu.data import FaceConData                      # noqa: E402
from gpu.train import train_torch, _param_r2, MODELS as NETS   # noqa: E402
from src.appearance.hirisplex import HirisplexPredictor, LABELS   # noqa: E402
from src.common import load_config                   # noqa: E402
from src.faces.morphable import load_face_model, render_parts  # noqa: E402

TARGET_FACES = 11000


def pack(arr, dtype):
    a = np.ascontiguousarray(arr, dtype=dtype)
    return {"b64": base64.b64encode(a.tobytes()).decode("ascii"), "shape": list(a.shape), "dtype": dtype}


def pack_i16(arr):
    """int16 with one global scale: half the bytes of float32, error < 1e-4 of the range."""
    a = np.asarray(arr, np.float64)
    scale = float(np.abs(a).max() / 32767.0) or 1.0
    q = np.round(a / scale).astype(np.int16)
    d = pack(q, "int16"); d["scale"] = scale
    return d


def head_mesh(fm):
    """Decimated mesh for the browser: whatever parts the model says to draw.

    Which parts those are is the face model's business, not the exporter's:
    `src.faces.morphable.render_parts` returns the skin plus the eyeballs for the ICT
    model and the whole mesh for a model without separate parts, so swapping the model
    does not touch this script. Without the eyeballs the sockets render as holes.
    """
    groups = render_parts(fm)
    budgets = [TARGET_FACES] + [500] * (len(groups) - 1)
    def submesh(g):                                   # drop vertices this part does not use
        vid = np.unique(g)
        remap = np.full(len(fm.mean), -1, np.int64); remap[vid] = np.arange(len(vid))
        return trimesh.Trimesh(fm.mean[vid], remap[g], process=False)
    parts = [submesh(g).simplify_quadric_decimation(face_count=b) for g, b in zip(groups, budgets)]
    v, f, part, off = [], [], [], 0
    for j, p in enumerate(parts):                     # part: 0 skin, 1 and 2 eyeballs
        v.append(np.asarray(p.vertices)); f.append(np.asarray(p.faces) + off); off += len(p.vertices)
        part.append(np.full(len(p.vertices), j, np.uint8))
    v, f, part = np.vstack(v), np.vstack(f), np.concatenate(part)
    _, nn = cKDTree(fm.mean).query(v)                 # decimated vertex -> original vertex
    return v, f, nn, part


def followup_results():
    """Follow-up experiments (PREREGISTRATION.md A9 to A21), read from their recorded files."""
    g = lambda f: json.load(open(os.path.join(ROOT, "gpu", f)))
    mean = lambda xs: round(float(np.mean([x[0] if isinstance(x, list) else x for x in xs])), 3)
    nonadd = {}
    for arm, f in (("Additive", "controls_na_addcal.json"), ("Dominance", "controls_na_dom.json"),
                   ("Epistasis", "controls_na_epi.json"), ("Mixed", "controls_na_mix.json")):
        c = g(f)
        nonadd[arm] = {"oracle_additive": mean(c["delta_oracle"]), "oracle_true": mean(c["delta_oracle_na"])}
    pairs = {}
    for lab, f in (("Epistasis, simulated DNA", "pair_screen_epi.json"), ("Mixed, simulated DNA", "pair_screen_mix.json"),
                   ("Mixed, real DNA", "pair_screen_kg_mix.json")):
        j = g(f)
        pairs[lab] = {"gain": round(j["pair_minus_na_mean"], 3), "t95": [round(x, 3) for x in j["pair_minus_na_t95"]],
                      "recall": [round(min(i["stage1_causal_recall"] for i in j["pair_info"]), 2),
                                 round(max(i["stage1_causal_recall"] for i in j["pair_info"]), 2)],
                      "precision": round(float(np.mean([i["precision_top75"] for i in j["pair_info"]])), 2)}
    power = []
    for lab, f in (("Simulated DNA, 150 causal SNPs", "controls_na_mix_d5.json"),
                   ("Simulated DNA, 300 causal SNPs", "controls_na_mix_c300_d5.json"),
                   ("Real DNA, 150 causal SNPs", "controls_kg_na_mix_c150.json"),
                   ("Real DNA, 300 causal SNPs", "controls_kg_na_mix.json")):
        power.append({"label": lab, "oracle_na": mean(g(f)["delta_oracle_na"])})
    tr = g("ancestry_transfer_kg_abs.json")["summary"]
    transfer = {k: {"in": round(v["abs_in_+SNP-screen"], 3), "out": round(v["abs_out_+SNP-screen"], 3),
                    "base_out": round(v["abs_out_cov+PC"], 3)} for k, v in tr.items()}
    return {"nonadd": nonadd, "pairs": pairs, "power": power, "power_threshold": 0.10, "transfer": transfer,
            "source": "gpu/controls_na_*.json, gpu/pair_screen_*.json, gpu/controls_*na_mix*.json, "
                      "gpu/ancestry_transfer_kg_abs.json; PREREGISTRATION.md A9 to A21"}


def recorded_results():
    C = json.load(open(os.path.join(ROOT, "gpu/controls.json")))
    R = json.load(open(os.path.join(ROOT, "gpu/report_back.json")))
    K = json.load(open(os.path.join(ROOT, "gpu/results_kg.json")))
    ms = lambda xs: [round(float(np.mean(xs)), 3), round(float(np.std(xs)), 3)]
    sim_models = {}
    for feat in ("pca", "screen"):
        row = R["results"][f"A matched N=3118 | {feat}"]
        sim_models[feat] = {"demographics": round(row["demographics"][0], 3)}
        for m in ("mlp", "transformer", "contrastive", "diffusion"):
            sim_models[feat][m] = ms(row[m]); sim_models[feat][m + "_mesh"] = ms(row[m + "_mesh"])
    perm = R["results"]["C NEGATIVE CONTROL permuted | screen"]
    scaling = []
    for n in (2182, 4000, 7000):
        row = R["results"][f"B large, train_n={n} | screen"]
        scaling.append({"n": n, "demographics": round(row["demographics"][0], 3),
                        **{m: round(float(np.mean(row[m])), 3) for m in ("mlp", "transformer", "contrastive", "diffusion")}})
    lm, ls = C["ladder_mean"], C["ladder_sd"]
    return {
        "simulated": {
            "label": "Simulated genotypes, simulated faces",
            "cohort": {"n": 3118, "n_snps": 5000, "train": 2182, "val": 467, "test": 469,
                       "n_causal": 150, "genetic_share": C["genetic_share"]},
            "ladder": {k: [round(lm[k], 3), round(ls[k], 3)] for k in lm},
            "delta": {"pca256": round(float(np.mean(C["delta_pca256"])), 3),
                      "screen": round(float(np.mean([d[0] if isinstance(d, list) else d for d in C["delta_screen"]])), 3),
                      "oracle": round(float(np.mean(C["delta_oracle"])), 3),
                      "permuted": round(float(np.mean([d[0] if isinstance(d, list) else d for d in C["delta_permuted"]])), 3),
                      "null_share": round(float(np.mean(C["delta_null_share"])), 3),
                      "hidden_causal": -0.001},
            "models": sim_models,
            "permuted": {m: round(float(perm[m][0]), 3) for m in ("demographics", "mlp", "transformer", "contrastive", "diffusion")},
            "scaling": scaling,
            "power_grid": C.get("power_grid"),
            "acceptance": C.get("acceptance"),
            "gwas_recovery": {"injected_detected": 14, "injected_total": 14, "bonferroni_false_hits": 0,
                              "non_injected": 246, "fpr_at_0_05": 0.028},
            "source": "gpu/controls.json (5 cohorts), gpu/report_back.json (3 training runs, RTX A4000)",
        },
        "kg": {**K, "label": "Real 1000 Genomes genotypes, simulated faces",
               "source": "gpu/results_kg.json"},
        "followups": followup_results(),
    }


def kg_results():
    """The 1000 Genomes cohort, read only from its six recorded files (report section 9.7)."""
    g = lambda f: json.load(open(os.path.join(ROOT, "gpu", f)))
    K, Q = g("results_kg.json"), g("rq6_rq7_kg.json")
    RB = g("report_back_kg.json")["results"]
    rd = Q["rq6"]["ridge_demo_snp"]; de = Q["rq6"]["demographics_region_error_mm"]
    regions = {r: {"gain_mm": v, "pct": 100 * v[0] / de[r], "demographics_mm": de[r]} for r, v in rd["region_gain_mm"].items()}
    screen = RB["A kg N=2573 | screen"]
    return {
        "kg": {**K, "label": "1000 Genomes cohort", "source": "gpu/results_kg.json",
               "runs": {m: screen[m] for m in ("mean_face", "demographics", "ridge_snp", "ridge_demo_snp", *NETS)},
               "runs_permuted": {m: RB["C NEGATIVE CONTROL permuted | screen"][m] for m in ("demographics", "ridge_demo_snp", *NETS)},
               "rq6": {"whole_head_gain_mm": rd["whole_head_gain_mm"], "regions": regions,
                       "landmarks": rd["landmark_gain_summary"],
                       "dims_improved": int(sum(x > 0 for x in rd["per_dim_r2_gain"])), "dims": len(rd["per_dim_r2_gain"]),
                       "source": "gpu/rq6_rq7_kg.json"},
               "rq7": {grp: {"n_test": v["n_test"], "gain_mm": v["gain_mm"]} for grp, v in Q["rq7"]["ridge_demo_snp"].items()}},
    }


MODEL_META = [
    {"key": "mean_face", "name": "Mean face", "uses": "nothing", "kind": "baseline"},
    {"key": "demographics", "name": "Demographics", "uses": "gender, age, height, weight, ancestry", "kind": "baseline"},
    {"key": "ridge_snp", "name": "Ridge, SNPs only", "uses": "256 screened SNPs", "kind": "linear"},
    {"key": "ridge_demo_snp", "name": "Ridge", "uses": "demographics + 256 screened SNPs", "kind": "linear"},
    {"key": "mlp", "name": "MLP", "uses": "demographics + 256 screened SNPs", "kind": "neural"},
    {"key": "transformer", "name": "Transformer", "uses": "demographics + 256 screened SNPs", "kind": "neural"},
    {"key": "contrastive", "name": "Contrastive", "uses": "demographics + 256 screened SNPs", "kind": "neural"},
    {"key": "diffusion", "name": "Diffusion", "uses": "demographics + 256 screened SNPs", "kind": "neural"},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/kg.yaml",
                    help="cohort config; config/kg.yaml = 1000 Genomes genotypes, synthetic faces")
    ap.add_argument("--subjects", type=int, default=36)
    ap.add_argument("--out", default=os.path.join(ROOT, "app/data/demo.js"),
                    help="a .js file (works from file:// on demo day) or a .json file")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--neural-preds", default=None,
                    help="folder with <model>_pred_seed0.npy from an identical seed-0 CPU run; "
                         "skips retraining the four networks (their test R2 is still checked)")
    ap.add_argument("--results-only", action="store_true",
                    help="replace only the recorded results in an existing demo.js; faces untouched")
    a = ap.parse_args()
    cfg_path = a.config if os.path.isabs(a.config) else os.path.join(ROOT, a.config)
    cfg = yaml.safe_load(open(cfg_path))
    is_kg = "genotype_source" in cfg["data"]
    results = kg_results if is_kg else recorded_results
    if a.results_only:
        raw = open(a.out).read()
        pre = "window.FACECON_DEMO="
        bundle = json.loads(raw[len(pre):].rstrip().rstrip(";")) if raw.startswith(pre) else json.loads(raw)
        bundle["results"] = results()
        text = json.dumps(bundle, separators=(",", ":"))
        with open(a.out, "w") as fh:
            fh.write((pre + text + ";\n") if a.out.endswith(".js") else text)
        print(f"updated results in {a.out}")
        return

    data_dir = cfg["data"]["out_dir"]
    print(f"loading {data_dir} (screened SNP features, train-only) ...", flush=True)
    import torch
    torch.manual_seed(0); np.random.seed(0)            # as gpu/run_all.py seed 0
    D = FaceConData(root=ROOT, features="screen", device="cpu", data_dir=data_dir)
    tr, va, te = D.tr, D.va, D.te
    demo, snp, beta = D.demo, D.snp_feat, D.beta
    print(f"  split {len(tr)} / {len(va)} / {len(te)}", flush=True)

    # ---- models (exactly gpu/train.py baselines and train_torch) -------------
    preds, cohort = {}, {}
    preds["mean_face"] = np.repeat(beta[tr].mean(0, keepdims=True), len(te), 0)
    lr = LinearRegression().fit(demo[tr], beta[tr])
    preds["demographics"] = lr.predict(demo[te])
    preds["ridge_snp"] = Ridge(alpha=10.0).fit(snp[tr], beta[tr]).predict(snp[te])
    r_tr = beta[tr] - lr.predict(demo[tr]); best, best_r2 = None, -np.inf
    for alpha in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6):
        m = Ridge(alpha=alpha).fit(snp[tr], r_tr)
        r2 = _param_r2(beta[va], lr.predict(demo[va]) + m.predict(snp[va]))
        if r2 > best_r2:
            best, best_r2 = m, r2
    preds["ridge_demo_snp"] = lr.predict(demo[te]) + best.predict(snp[te])
    for name in NETS:
        f = a.neural_preds and os.path.join(a.neural_preds, f"{name}_pred_seed0.npy")
        if f and os.path.isfile(f):
            preds[name] = np.load(f); print(f"  {name}: seed-0 predictions from {f}", flush=True)
        else:
            print(f"  training {name} (best-validation checkpoint) ...", flush=True)
            torch.manual_seed(0); np.random.seed(0)
            preds[name] = train_torch(name, D, a.epochs, 1e-3, 256, True, "cpu", 10, 4, quiet=True, return_pred=True)["pred"]
    for k, p in preds.items():
        ev = D.evaluate(beta[te], p)
        cohort[k] = {"param_r2": round(ev["param_r2"], 3), "mesh_mm": round(ev["mesh_mm"], 3)}
        print(f"  {k:16s} test R2 {ev['param_r2']:+.4f}   mesh {ev['mesh_mm']:.3f} mm", flush=True)

    # ---- the fits must reproduce the recorded runs before anything is written --
    if is_kg:
        rec = json.load(open(os.path.join(ROOT, "gpu/report_back_kg.json")))["results"]["A kg N=2573 | screen"]
        bad = []
        for k in preds:
            runs = rec[k]
            lo, hi = min(runs) - 0.005, max(runs) + 0.005     # one CPU seed inside the recorded seeds' range
            if not lo <= cohort[k]["param_r2"] <= hi:
                bad.append(f"{k}: {cohort[k]['param_r2']} not in recorded [{min(runs)}, {max(runs)}]")
        gain = D.evaluate(beta[te], preds["demographics"])["mesh_mm"] - D.evaluate(beta[te], preds["ridge_demo_snp"])["mesh_mm"]
        rq6 = json.load(open(os.path.join(ROOT, "gpu/rq6_rq7_kg.json")))["rq6"]["ridge_demo_snp"]["whole_head_gain_mm"][0]
        if round(gain, 3) != round(rq6, 3):
            bad.append(f"ridge whole-head gain {gain:.4f} mm, recorded {rq6:.4f}")
        if bad:
            raise SystemExit("fits do not reproduce the recorded runs, nothing written:\n  " + "\n  ".join(bad))
        print(f"  reproduces the recorded runs; ridge whole-head gain {gain:.3f} mm", flush=True)

    # ---- demo subjects: test people, every (ancestry, gender) cell --------------
    ds = np.load(os.path.join(ROOT, data_dir, "dataset.npz"), allow_pickle=True)
    anc = ds["ancestry"]; sex = ds["demographics"][:, 0]
    from generate_matched import _draw_matched_demographics
    _, _, age = _draw_matched_demographics(cfg, anc, sex=sex if is_kg else None)
    if is_kg:
        gnames = [str(x) for x in np.load(os.path.join(ROOT, cfg["data"]["genotype_source"]), allow_pickle=True)["superpop_names"]]
    else:
        gnames = list("ABC")
    rng = np.random.default_rng(20261118)
    cells = {}
    for j, i in enumerate(te):
        cells.setdefault((int(anc[i]), int(sex[i])), []).append(j)
    for key in cells:
        cells[key] = list(rng.permutation(cells[key]))
    pick = []
    while len(pick) < min(a.subjects, len(te)):         # round-robin over the cells
        for key in sorted(cells):
            if cells[key] and len(pick) < a.subjects:
                pick.append(cells[key].pop(0))
    pick = sorted(pick)

    # ---- per-subject numbers (full-resolution mesh, as in the report) -------
    def mesh_err(bt, bp):
        return float(np.linalg.norm(D.decode_mm(bp[None]) - D.decode_mm(bt[None]), axis=2).mean())
    hps = HirisplexPredictor().predict_proba(np.clip(ds["hps_markers"], 0, 2))
    subjects = []
    for j in pick:
        i = int(te[j])
        subjects.append({
            "id": str(ds["subject_ids"][i]),
            "sex": "male" if sex[i] == 1 else "female",
            "age": round(float(age[i]), 1),
            "height_z": round(float(ds["demographics"][i, 3]), 2),
            "weight_z": round(float(ds["demographics"][i, 4]), 2),
            "group": gnames[int(anc[i])],
            "beta_true": [round(float(x), 5) for x in beta[i]],
            "pred": {k: [round(float(x), 5) for x in p[j]] for k, p in preds.items()},
            "mesh_mm": {k: round(mesh_err(beta[i], p[j]), 3) for k, p in preds.items()},
            "appearance": {t: [round(float(x), 4) for x in hps[t][i]] for t in hps},
        })

    # ---- mesh for the browser: decimated head, basis in mm ------------------
    v, f, nn, part = head_mesh(load_face_model(load_config(cfg_path)))
    K = D.basis.shape[0]
    basis = D.basis.reshape(K, D.V, 3)[:, nn, :] * D.mm_per_unit       # (K, Vd, 3) in mm per unit beta
    mean = D.mean[nn] * D.mm_per_unit
    bundle = {
        "note": "1000 Genomes genotypes, synthetic faces generated from known genetic effects." if is_kg
                else "Simulated faces. Not a statement about any real person or real accuracy.",
        "mode": "kg" if is_kg else "synthetic_matched",
        "units": "mm",
        "mesh": {"mean": pack(mean, "float32"), "faces": pack(f, "uint32"), "basis": pack_i16(basis), "part": pack(part, "uint8")},
        "models": MODEL_META,
        "cohort": {"n_test": int(len(te)), "groups": gnames},
        "cohort_metrics": cohort,
        "cohort_metrics_note": f"This export's own CPU fits (networks: seed 0) on the test set (n={len(te)}). "
                               "Headline numbers in the Results tab are the recorded multi-run figures.",
        "appearance_labels": LABELS,
        "subjects": subjects,
        "results": results(),
    }
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    text = json.dumps(bundle, separators=(",", ":"))
    with open(a.out, "w") as fh:          # a script, not JSON: fetch() is blocked on file:// pages
        fh.write(("window.FACECON_DEMO=" + text + ";\n") if a.out.endswith(".js") else text)
    print(f"wrote {a.out}  ({os.path.getsize(a.out)/1e6:.1f} MB, {len(subjects)} subjects, "
          f"{len(v)} vertices, {len(f)} triangles)")


if __name__ == "__main__":
    main()
