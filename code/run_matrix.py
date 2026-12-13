"""
run_matrix.py  (원 저장소의 CIFAR-10 폴더에서 실행)

대체 모델(32-bit / QAA 전 N-bit / QAA 후 N-bit)마다 attack.py 로 적대 이미지를 만들고,
evaluate.py 로 타겟 모델들의 전이 공격 성공률(ASR)을 구해 CSV로 저장한다.
이미 생성된 적대 이미지(images.npy)는 건너뛰고 평가만 다시 한다.

사용 예
  python run_matrix.py --attacks pgd --qaa_ids 13001 13002 13003
  python run_matrix.py --attacks pgd --skip_baselines --qaa_ids 13131      # QAA 모델만 평가
  python run_matrix.py --bit 3 --attacks pgd --skip_fp32 --qaa_ids 13001   # 3-bit 대체 모델
  python run_matrix.py --attacks pgd --targets resnet34 googlenet          # 다른 타겟으로 평가
  python run_matrix.py --force                                             # 적대 이미지를 다시 생성

출력
  --out           substitute, attack, target, asr_percent
  --out_whitebox  substitute, attack, clean_acc(대체 모델 정상 정확도), whitebox_asr
                  (적대 이미지를 새로 만든 경우에만 기록된다)
"""
import argparse
import csv
import os
import re
import statistics
import subprocess
import sys

DEFAULT_TARGETS = ["resnet18", "resnet50", "vgg19_bn", "densenet121", "mobilenet_v2"]
DEFAULT_ATTACKS = ["pgd", "mi_fgsm", "ci_fgsm", "fia"]

ASR_RE = re.compile(r"attack success rate:\s*([0-9]*\.?[0-9]+)")
CLEAN_RE = re.compile(r"clean_acc:\s*([0-9]*\.?[0-9]+)")


def substitutes(qaa_ids, bit=2):
    """(표시 이름, attack.py 추가 인자, 적대 이미지 상위 폴더)"""
    b = str(bit)
    subs = [
        ("FP32", ["--quantize_method", "fp", "--w_bit", "32", "--a_bit", "32"],
         "./adv_imgs/fp/resnet56_w32a32"),
        (f"{b}bit_preQAA", ["--quantize_method", "apot", "--w_bit", b, "--a_bit", b],
         f"./adv_imgs/apot/resnet56_w{b}a{b}"),
    ]
    for cid in qaa_ids:
        # 주의: --stochastic은 type=bool 이라 '0'을 넣어도 True가 된다. QAA에만 '1'을 준다.
        subs.append((
            f"{b}bit_QAA_{cid}",
            ["--quantize_method", "apot", "--w_bit", b, "--a_bit", b,
             "--ckpt_name", cid, "--stochastic", "1"],
            f"./adv_imgs/apot/resnet56_{cid}_w{b}a{b}_stochastic",
        ))
    return subs


def run(cmd):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    return p.returncode, p.stdout, p.stderr


def last_float(regex, text):
    found = regex.findall(text)
    return float(found[-1]) if found else None


def save_csv(args, rows, wb_rows):
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["substitute", "attack", "target", "asr_percent"])
        w.writeheader()
        w.writerows(rows)
    if wb_rows:
        with open(args.out_whitebox, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["substitute", "attack", "clean_acc", "whitebox_asr"])
            w.writeheader()
            w.writerows(wb_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attacks", nargs="+", default=DEFAULT_ATTACKS)
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS,
                    help="평가할 타겟 모델(checkpoints/fp/<이름>.pt). 보류 타겟 검증에 사용")
    ap.add_argument("--bit", type=int, default=2, help="대체 모델 비트폭 (QAA 전 모델과 QAA 모델 모두)")
    ap.add_argument("--skip_fp32", action="store_true", help="32-bit 대체 모델만 건너뜀")
    ap.add_argument("--skip_baselines", action="store_true",
                    help="32-bit와 QAA 전 대체 모델은 평가하지 않고 --qaa_ids 만 평가")
    ap.add_argument("--qaa_ids", nargs="+", default=["120603"])
    ap.add_argument("--device", default="0")
    ap.add_argument("--force", action="store_true", help="이미 있는 적대 이미지도 다시 생성 (같은 ID로 모델을 다시 학습했을 때 필요)")
    ap.add_argument("--out", default="results_matrix.csv")
    ap.add_argument("--out_whitebox", default="results_whitebox.csv")
    args = ap.parse_args()

    py = sys.executable
    TARGETS = args.targets
    rows, wb_rows = [], []

    subs = substitutes(args.qaa_ids, args.bit)
    if args.skip_baselines:
        subs = [x for x in subs if x[0].startswith(f"{args.bit}bit_QAA_")]
    elif args.skip_fp32:
        subs = [x for x in subs if x[0] != "FP32"]
    for sub_name, sub_args, sub_dir in subs:
        for atk in args.attacks:
            out_dir = f"{sub_dir}/{atk}"
            img_path = os.path.join(out_dir, "images.npy")

            if args.force or not os.path.exists(img_path):
                print(f"[attack] {sub_name} / {atk}", flush=True)
                cmd = [py, "attack.py", "--attack", atk, "--arch", "resnet56",
                       "--device", args.device] + sub_args
                code, out, err = run(cmd)
                if code != 0 or not os.path.exists(img_path):
                    print(f"  !! attack 실패 ({sub_name}/{atk}). 마지막 오류:\n"
                          + "\n".join(err.strip().splitlines()[-8:]), flush=True)
                    continue
                wb_rows.append({
                    "substitute": sub_name, "attack": atk,
                    "clean_acc": last_float(CLEAN_RE, out),
                    "whitebox_asr": last_float(ASR_RE, out),
                })
            else:
                print(f"[skip] {sub_name} / {atk} (이미 있음)", flush=True)

            for tgt in TARGETS:
                cmd = [py, "evaluate.py", "--arch", tgt, "--quantize_method", "standard_fp",
                       "--w_bit", "32", "--a_bit", "32", "--output_dir", out_dir,
                       "--device", args.device]
                code, out, err = run(cmd)
                asr = last_float(ASR_RE, out)
                if code != 0 or asr is None:
                    print(f"  !! evaluate 실패 ({sub_name}/{atk}/{tgt})", flush=True)
                    continue
                rows.append({"substitute": sub_name, "attack": atk,
                             "target": tgt, "asr_percent": round(asr * 100, 2)})
                print(f"  {tgt:<13} {asr * 100:6.2f}", flush=True)
        save_csv(args, rows, wb_rows)

    save_csv(args, rows, wb_rows)

    # 요약 출력
    print("\n===== 요약 (ASR %, 5개 타겟 평균) =====")
    for atk in args.attacks:
        print(f"\n[{atk}]")
        print(f"{'substitute':<18}" + "".join(f"{t:<14}" for t in TARGETS) + "avg")
        by_sub = {}
        for r in rows:
            if r["attack"] == atk:
                by_sub.setdefault(r["substitute"], {})[r["target"]] = r["asr_percent"]
        for sub, d in by_sub.items():
            vals = [d[t] for t in TARGETS if t in d]
            avg = sum(vals) / len(vals) if vals else float("nan")
            print(f"{sub:<18}" + "".join(f"{d.get(t, float('nan')):<14.2f}" for t in TARGETS)
                  + f"{avg:.2f}")

        qaa = [s for s in by_sub if "bit_QAA_" in s]
        if len(qaa) >= 2:
            print(f"-- QAA 시드 {len(qaa)}개 평균±표준편차(표본)")
            line = f"{'mean±std':<18}"
            avgs = []
            for t in TARGETS:
                v = [by_sub[s][t] for s in qaa if t in by_sub[s]]
                if len(v) >= 2:
                    line += f"{statistics.mean(v):.2f}±{statistics.stdev(v):.2f}".ljust(14)
                else:
                    line += "n/a".ljust(14)
            for s in qaa:
                vals = [by_sub[s][t] for t in TARGETS if t in by_sub[s]]
                if vals:
                    avgs.append(sum(vals) / len(vals))
            if len(avgs) >= 2:
                line += f"{statistics.mean(avgs):.2f}±{statistics.stdev(avgs):.2f}"
            print(line)

    print(f"\n저장: {args.out}" + (f", {args.out_whitebox}" if wb_rows else ""))


if __name__ == "__main__":
    main()
