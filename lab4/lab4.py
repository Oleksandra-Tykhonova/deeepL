"""
ЛР4. FP32 проти INT8.

Модель з ЛР3 (ResNet-18) експортується в ONNX, квантується статично в INT8,
після чого порівнюються якість, розмір файлу і затримка на CPU.

Запуск:
    uv run python lab4.py --data <тека з seg_train/ і seg_test/>
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision
from onnx import numpy_helper
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import transforms

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

# нормалізація ImageNet, така сама як у ЛР3
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Контрольні значення з ЛР3
MODEL_BYTES = 44_796_491
MODEL_SHA256 = "6d6114c0ca51482c6880aff897457ab2781dd71b53fafe128b40891e649c99bf"
SPLIT_CHECK = {"train": (1200, 11_993_084), "test": (1502, 33_351_444)}
CALIB_SIZE = 200
CALIB_NAME_SUM = 1_921_470
CALIB_PER_CLASS = {"buildings": 40, "forest": 35, "glacier": 36,
                   "mountain": 33, "sea": 29, "street": 27}

BATCH_SIZE = 64
N_WARMUP = 20
N_MEASURED = 100
N_ROUNDS = 3


def error(msg):
    sys.exit(f"ПОМИЛКА: {msg}")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def size_mb(path):
    return path.stat().st_size / 1e6


def mark(ok):
    return "✓" if ok else "✗"


# --------------------------------------------------- дані і модель

def load_model(path):
    """Завантажує ResNet-18 з чекпойнта ЛР3 і перевіряє, що це той самий файл."""
    n_bytes = path.stat().st_size
    sha = file_sha256(path)
    info = {
        "path": str(path),
        "bytes": n_bytes,
        "sha256": sha,
        "matches_lab3": n_bytes == MODEL_BYTES and sha == MODEL_SHA256,
    }
    if not info["matches_lab3"]:
        print(f"  УВАГА: {path} має {n_bytes} байт і SHA-256 {sha}, "
              f"а збережена в ЛР3 модель — {MODEL_BYTES} байт, {MODEL_SHA256}.")

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["classes"] != CLASSES:
        error(f"порядок класів {ckpt['classes']} відрізняється від ЛР3")

    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, len(CLASSES))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    meta = {}
    for key in ["regime", "seed", "classes", "img_size"]:
        meta[key] = ckpt[key]
    return model, meta, info


def read_split(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def names_sum(rows):
    # файли в датасеті названі числами (12345.jpg), тому сума номерів працює як проста контрольна сума вибірки
    return sum(int(Path(r["file"]).stem) for r in rows)


def check_split(rows):
    result = {}
    for part, (n_expected, sum_expected) in SPLIT_CHECK.items():
        part_rows = [r for r in rows if r["part"] == part]
        n = len(part_rows)
        s = names_sum(part_rows)
        result[part] = {
            "n": n,
            "name_sum": s,
            "expected": [n_expected, sum_expected],
            "match": n == n_expected and s == sum_expected,
        }
    return result


def image_path(data_dir, row):
    if row["part"] == "train":
        sub = "seg_train/seg_train"
    else:
        sub = "seg_test/seg_test"
    return data_dir / sub / row["label"] / row["file"]


def load_images(data_dir, rows, size):
    """Читає зображення в масив (N, 3, size, size) з тією ж обробкою, що в ЛР3"""
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    images = np.empty((len(rows), 3, size, size), dtype=np.float32)
    for i, row in enumerate(rows):
        with Image.open(image_path(data_dir, row)) as img:
            images[i] = tf(img.convert("RGB")).numpy()
    return images


def pick_calibration(rows):
    train = sorted([r for r in rows if r["part"] == "train"], key=lambda r: r["file"])
    idx = np.random.default_rng(0).permutation(len(train))[:CALIB_SIZE]
    return [train[i] for i in idx]



def export_onnx(model, size, path):
    dummy = torch.zeros(1, 3, size, size)
    torch.onnx.export(
        model, (dummy,), str(path),
        dynamo=False,
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )


def make_session(path):
    # один потік, щоб затримки FP32 і INT8 можна було нормально порівнювати
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def predict_onnx(sess, x):
    logits = []
    for i in range(0, len(x), BATCH_SIZE):
        out = sess.run(["logits"], {"input": x[i:i + BATCH_SIZE]})
        logits.append(out[0])
    return np.concatenate(logits)


def predict_torch(model, x):
    logits = []
    with torch.no_grad():
        for i in range(0, len(x), BATCH_SIZE):
            batch = torch.from_numpy(x[i:i + BATCH_SIZE])
            logits.append(model(batch).numpy())
    return np.concatenate(logits)


def count_ops(path):
    counts = {}
    for node in onnx.load(str(path)).graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return counts


class CalibReader(CalibrationDataReader):
    """Віддає калібрувальні зображення по одному"""

    def __init__(self, images):
        self.images = images
        self.pos = 0

    def get_next(self):
        if self.pos >= len(self.images):
            return None
        batch = self.images[self.pos:self.pos + 1]
        self.pos += 1
        return {"input": batch}


def quantize(prep_path, out_path, calib_images, per_channel):
    """Статична квантизація. Повертає час у секундах."""
    t0 = time.perf_counter()
    quantize_static(
        str(prep_path), str(out_path), CalibReader(calib_images),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return time.perf_counter() - t0


# ---------------------------------------------------------------- метрики

def quality(y, pred, ref):
    """Якість моделі та парне порівняння з FP32 (ref — передбачення FP32).

    b — скільки зображень модель вгадала, а FP32 ні, c - навпаки.
    Різниця вважається не шумом, якщо |b - c| > 2 * sqrt(b + c).
    """
    n = len(y)
    correct = pred == y
    correct_ref = ref == y
    b = int(np.sum(correct & ~correct_ref))
    c = int(np.sum(~correct & correct_ref))
    acc = float(correct.mean())
    f1 = f1_score(y, pred, average="macro", labels=list(range(len(CLASSES))))
    return {
        "macro_f1": float(f1),
        "accuracy": acc,
        "agreement_with_fp32": float((pred == ref).mean()),
        "b": b,
        "c": c,
        "delta_acc": (b - c) / n,
        "se_delta_acc": math.sqrt(b + c) / n,
        "differs_from_noise": abs(b - c) > 2 * math.sqrt(b + c),
        "se_single_model": math.sqrt(acc * (1 - acc) / n),
    }


def print_quality(name, q):
    print(f"  {name}: F1={q['macro_f1']:.4f} acc={q['accuracy']:.4f} згода={q['agreement_with_fp32']:.4f} "
          f"b={q['b']} c={q['c']} Δacc={q['delta_acc']:+.4f}±{q['se_delta_acc']:.4f}")


def channel_ranges(path):
    """Для кожної згортки рахує r = max(alpha) / median(alpha), alpha[c] = max|w| у каналі c.

    log2(r) - скільки бітів втрачає медіанний канал, якщо взяти один крок
    квантизації на весь тензор замість окремого кроку для кожного каналу.
    """
    model = onnx.load(str(path))
    weights = {}
    for init in model.graph.initializer:
        weights[init.name] = numpy_helper.to_array(init)

    convs = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        w = weights[node.input[1]]
        alpha = np.abs(w).reshape(w.shape[0], -1).max(axis=1)
        r = float(alpha.max() / np.median(alpha))
        convs.append({"node": node.name, "shape": list(w.shape), "r": r, "bits": math.log2(r)})

    median_r = float(np.median([conv["r"] for conv in convs]))
    top3 = sorted(convs, key=lambda conv: -conv["r"])[:3]
    return {"convs": convs, "top3": top3, "median_r": median_r, "median_bits": math.log2(median_r)}


def measure_latency(sessions, x):
    """Затримка sess.run на одному зображенні, у мілісекундах"""
    feed = {"input": x}
    times = {name: [] for name in sessions}
    for _ in range(N_ROUNDS):
        for name, sess in sessions.items():
            for _ in range(N_WARMUP):
                sess.run(None, feed)
            round_ms = []
            for _ in range(N_MEASURED):
                t0 = time.perf_counter()
                sess.run(None, feed)
                round_ms.append((time.perf_counter() - t0) * 1000)
            times[name].append(round_ms)

    result = {}
    for name, rounds in times.items():
        all_ms = np.concatenate(rounds)
        result[name] = {
            "p50_ms": float(np.percentile(all_ms, 50)),
            "p95_ms": float(np.percentile(all_ms, 95)),
            "p50_by_round_ms": [float(np.percentile(r, 50)) for r in rounds],
            "all_ms": [[float(t) for t in r] for r in rounds],
        }
    return result



def cpu_name():
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True)
            return out.strip()
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "win32":
            return platform.processor()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or platform.machine()


def int8_features():
    if sys.platform.startswith("linux"):
        flags = set()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                break
        wanted = {"avx2", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8"}
        return sorted(flags & wanted)

    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            out = subprocess.check_output(["sysctl", "-a"], text=True)
        except (OSError, subprocess.CalledProcessError):
            return []
        found = []
        for line in out.splitlines():
            is_int8 = line.startswith(("hw.optional.arm.FEAT_DotProd", "hw.optional.arm.FEAT_I8MM"))
            if is_int8 and line.strip().endswith("1"):
                found.append(line.split(":")[0])
        return sorted(found)

    return []


def get_environment():
    return {
        "cpu": cpu_name(),
        "machine": platform.machine(),
        "cpu_int8_features": int8_features(),
        "logical_cpus": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "providers": ["CPUExecutionProvider"],
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "latency_batch_size": 1,
        "quality_batch_size": BATCH_SIZE,
    }



def main():
    parser = argparse.ArgumentParser(description="ЛР4: FP32 проти INT8")
    parser.add_argument("--model", type=Path, default=Path("../lab3/lab3_model.pt"))
    parser.add_argument("--split", type=Path, default=Path("../lab3/split.csv"))
    parser.add_argument("--data", type=Path, required=True, help="тека з seg_train/ і seg_test/")
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "lab4_fp32.onnx"
    prep_path = out_dir / "lab4_prep.onnx"  # проміжний файл після quant_pre_process
    int8_path = out_dir / "lab4_int8.onnx"
    int8_pt_path = out_dir / "lab4_int8_per_tensor.onnx"
    results_path = out_dir / "lab4_results.json"

    results = {"environment": get_environment()}

    # ---- 0. перевірка моделі й поділу
    print("[0] Модель і поділ")
    model, meta, model_info = load_model(args.model)
    size = int(meta["img_size"])
    results["model"] = model_info
    results["model"].update(meta)
    print(f"  {args.model}: {model_info['bytes']} байт, SHA-256 {model_info['sha256'][:16]}…, "
          f"режим {meta['regime']}, зерно {meta['seed']}, img_size {size}")

    rows = read_split(args.split)
    split_check = check_split(rows)
    results["split_check"] = split_check
    for part, v in split_check.items():
        print(f"  {part}: {v['n']} / {v['name_sum']} {mark(v['match'])}")
    if not all(v["match"] for v in split_check.values()):
        error("поділ не збігається з контрольною таблицею")

    test_rows = [r for r in rows if r["part"] == "test"]
    y = np.array([CLASSES.index(r["label"]) for r in test_rows])
    x_test = load_images(args.data, test_rows, size)

    # ---- 1. експорт в ONNX і порівняння з PyTorch
    print("\n[1] Експорт і перевірка відповідності")
    t0 = time.perf_counter()
    export_onnx(model, size, fp32_path)
    export_s = time.perf_counter() - t0

    logits_torch = predict_torch(model, x_test)
    fp32_sess = make_session(fp32_path)
    logits_fp32 = predict_onnx(fp32_sess, x_test)
    ops = count_ops(fp32_path)
    pred_torch = logits_torch.argmax(1)
    pred_fp32 = logits_fp32.argmax(1)

    results["export"] = {
        "seconds": export_s,
        "max_abs_logit_diff": float(np.abs(logits_fp32 - logits_torch).max()),
        "argmax_agreement": float((pred_torch == pred_fp32).mean()),
        "macro_f1_torch": float(f1_score(y, pred_torch, average="macro")),
        "macro_f1_onnx_fp32": float(f1_score(y, pred_fp32, average="macro")),
        "conv_nodes": ops.get("Conv", 0),
        "batchnorm_nodes": ops.get("BatchNormalization", 0),
        "op_counts": ops,
    }
    for key, value in results["export"].items():
        if key != "op_counts":
            print(f"  {key}: {value}")

    # ---- 2. калібрування і квантизація
    print("\n[2] Калібрування й квантизація")
    calib = pick_calibration(rows)
    per_class = {}
    for cls in CLASSES:
        per_class[cls] = sum(r["label"] == cls for r in calib)
    calib_sum = names_sum(calib)
    calib_ok = (len(calib) == CALIB_SIZE
                and calib_sum == CALIB_NAME_SUM
                and per_class == CALIB_PER_CLASS)
    results["calibration"] = {
        "n": len(calib),
        "name_sum": calib_sum,
        "per_class": per_class,
        "files": [r["file"] for r in calib],
        "match": calib_ok,
    }
    print(f"  {len(calib)} зображень, сума імен {calib_sum}, {per_class} {mark(calib_ok)}")
    if not calib_ok:
        error("калібрувальна вибірка не збігається з контрольною")

    x_calib = load_images(args.data, calib, size)
    t0 = time.perf_counter()
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
    prep_s = time.perf_counter() - t0
    quant_s = quantize(prep_path, int8_path, x_calib, per_channel=True)
    results["quantization"] = {"pre_process_seconds": prep_s, "quantize_static_seconds": quant_s}
    print(f"  експорт {export_s:.2f} с; quant_pre_process {prep_s:.2f} с; quantize_static {quant_s:.2f} с")

    # ---- 3. якість FP32 і INT8 на test
    print("\n[3] Якість")
    int8_sess = make_session(int8_path)
    pred_int8 = predict_onnx(int8_sess, x_test).argmax(1)
    results["quality"] = {
        "fp32": quality(y, pred_fp32, pred_fp32),
        "int8": quality(y, pred_int8, pred_fp32),
    }
    for name, q in results["quality"].items():
        print_quality(name, q)

    # ---- 4. per-tensor замість per-channel
    print("\n[4] Дослід із потензорними вагами")
    ranges = channel_ranges(fp32_path)
    results["channel_ranges"] = ranges
    for conv in ranges["top3"]:
        print(f"  {conv['node']}: r = {conv['r']:.2f}")
    print(f"  медіана r = {ranges['median_r']:.2f} ({ranges['median_bits']:.2f} біта)")

    quant_pt_s = quantize(prep_path, int8_pt_path, x_calib, per_channel=False)
    pred_pt = predict_onnx(make_session(int8_pt_path), x_test).argmax(1)
    results["per_tensor"] = {"quantize_static_seconds": quant_pt_s}
    results["per_tensor"].update(quality(y, pred_pt, pred_fp32))
    print_quality("per-tensor", results["per_tensor"])

    # ---- 5. затримка і розмір файлу
    print("\n[5] Затримка")
    one_image = np.ascontiguousarray(x_test[:1])
    lat = measure_latency({"fp32": fp32_sess, "int8": int8_sess}, one_image)
    fp32_lat = lat["fp32"]
    int8_lat = lat["int8"]
    fp32_lat["file_mb"] = size_mb(fp32_path)
    int8_lat["file_mb"] = size_mb(int8_path)
    lat["file_mb_int8_per_tensor"] = size_mb(int8_pt_path)
    lat["speedup_p50"] = fp32_lat["p50_ms"] / int8_lat["p50_ms"]
    lat["speedup_p95"] = fp32_lat["p95_ms"] / int8_lat["p95_ms"]
    lat["size_ratio"] = fp32_lat["file_mb"] / int8_lat["file_mb"]

    # Зміну вважаємо виміряною, якщо відрізки [min, max] медіан за раундами для FP32 і INT8 не перетинаються.
    fp32_lo, fp32_hi = min(fp32_lat["p50_by_round_ms"]), max(fp32_lat["p50_by_round_ms"])
    int8_lo, int8_hi = min(int8_lat["p50_by_round_ms"]), max(int8_lat["p50_by_round_ms"])
    lat["intervals_overlap"] = fp32_lo <= int8_hi and int8_lo <= fp32_hi
    lat["change_measured"] = not lat["intervals_overlap"]
    results["latency"] = lat

    for name in ["fp32", "int8"]:
        v = lat[name]
        rounds = [round(t, 2) for t in v["p50_by_round_ms"]]
        print(f"  {name}: {v['file_mb']:.2f} МБ, p50 {v['p50_ms']:.2f} мс, p95 {v['p95_ms']:.2f} мс, "
              f"раунди {rounds}")
    print(f"  прискорення p50 {lat['speedup_p50']:.2f}, розмір ×{lat['size_ratio']:.2f}, "
          f"зміна виміряна: {lat['change_measured']}")

    with open(results_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    prep_path.unlink(missing_ok=True)
    print(f"\nРезультати: {results_path}")


if __name__ == "__main__":
    main()
