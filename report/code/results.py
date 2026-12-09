"""Recompute the archived benchmark tables from the case manifest and per-case scores."""
import csv
from math import isfinite
from statistics import fmean


CONFIRMATION = ("observed", "inverse", "direct", "tv", "existing", "full",
                "hqs3_scale", "classical_tv", "bm3d_hqs")
CONTROL_STEPS = {"observed": 0, "inverse": 0, "bm3d_hqs": 8, "classical_tv": 6000}


def read_rows(directory, filename):
    with (directory / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def paired_summary(scores, cases, control):
    differences = [scores[case, "full"][0] - scores[case, control][0] for case in cases]
    wins = sum(gain > 0 for gain in differences)
    return f"{fmean(differences):+.3f} dB ({wins}/{len(cases)} wins)"


def summarize(directory):
    manifest = {}
    for row in read_rows(directory, "cases.csv"):
        case = row["case"]
        if case in manifest:
            raise ValueError(f"Duplicate case in cases.csv: {case}")
        if row["group"] not in ("confirmation", "development", "noise_repeat"):
            raise ValueError(f"Unknown group for {case}: {row['group']}")
        manifest[case] = row
    scores = {}
    for row in read_rows(directory, "scores.csv"):
        case, method = row["case"], row["method"]
        key = (case, method)
        if case not in manifest or key in scores:
            raise ValueError(f"Unknown case or duplicate score for {key}")
        if int(row["step"]) != CONTROL_STEPS.get(method, 1500):
            raise ValueError(f"Unexpected evaluation step for {key}")
        psnr, ssim = float(row["psnr"]), float(row["ssim"])
        if not (isfinite(psnr) and isfinite(ssim)):
            raise ValueError(f"Nonfinite metric for {key}")
        scores[key] = psnr, ssim

    confirmation = [case for case, row in manifest.items() if row["group"] == "confirmation"]
    development = [case for case, row in manifest.items() if row["group"] == "development"]
    repeat = [case for case, row in manifest.items() if row["group"] == "noise_repeat"]
    print("Confirmation        PSNR (dB)   SSIM     Full minus comparison")
    for method in CONFIRMATION:
        psnr, ssim = zip(*(scores[case, method] for case in confirmation))
        comparison = "reference" if method == "full" else paired_summary(scores, confirmation, method)
        print(f"{method:19} {fmean(psnr):8.3f}    {fmean(ssim):.4f}   {comparison}")

    by_regime = {}
    for case in confirmation:
        by_regime.setdefault(manifest[case]["regime"], []).append(case)
    print("\nConfirmation by regime   Cases   Direct dB    Full dB   Full SSIM   Full minus direct")
    for regime, cases in by_regime.items():
        direct_psnr = fmean(scores[case, "direct"][0] for case in cases)
        full_psnr, full_ssim = zip(*(scores[case, "full"] for case in cases))
        print(f"{regime:23} {len(cases):5}   {direct_psnr:9.3f}   {fmean(full_psnr):8.3f}"
              f"      {fmean(full_ssim):.4f}   {paired_summary(scores, cases, 'direct')}")

    print("\nDevelopment         Full minus control")
    for method in ("existing", "physical", "physical_consistency", "physical_scale"):
        print(f"{method:22} {paired_summary(scores, development, method)}")
    identity_cases = [case for case in development
                      if manifest[case]["regime"] in ("standard_low", "strong_high")]
    print(f"{'identity_residual':22} {paired_summary(scores, identity_cases, 'identity_residual')}")

    print("\nRepeated noise      Full minus control")
    for method in ("direct", "tv"):
        print(f"{method:22} {paired_summary(scores, repeat, method)}")
