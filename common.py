"""Общий ввод-вывод и запуск HiGHS с сохранением его собственного журнала."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SEED = 10226
TOL = 1e-7
AUTHOR = "Ульянин Михаил Юрьевич · Б24-527"
VARIANT = "N = 26, Q = 2, Y = 26. V = 1 + (482 mod 20) = 3. Seed = 10226."
LP_OPTIONS = {"presolve": True, "disp": True}
MIP_OPTIONS = {"presolve": True, "mip_rel_gap": 0.0, "disp": True}
LABEL = {0: "optimal", 1: "limit", 2: "infeasible", 3: "unbounded", 4: "error"}


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_csv(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def optimal(result):
    if not result.success:
        raise RuntimeError(f"HiGHS: {LABEL.get(result.status, result.status)}, {result.message}")
    return result


def fmt(number, digits=2):
    return f"{number:z,.{digits}f}".replace(",", " ").replace(".", ",")


def md_table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(r) for r in rows)])


def pyplot():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mephi-lp-mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 160, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10})
    return plt


def launch(script, generator, experiments):
    root = Path(script).resolve().parent
    data_path = root / "data.json"
    out = root / "results"
    out.mkdir(exist_ok=True)
    if sys.argv[1:] == ["--generate"]:
        save_json(data_path, generator())
        print(f"Данные записаны в {data_path}")
        return
    if sys.argv[1:] == ["--worker"]:
        experiments(read_json(data_path), out)
        return
    if sys.argv[1:]:
        raise SystemExit("Использование: python main.py [--generate]")
    # Дочерний процесс позволяет записать и сообщения нативного кода HiGHS.
    with (out / "solver.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run([sys.executable, "-u", str(root / "main.py"), "--worker"],
                              stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        print((out / "solver.log").read_text(encoding="utf-8")[-3500:], file=sys.stderr)
        raise SystemExit(proc.returncode)
    print(f"Расчёт и проверка завершены. Отчёт: {root / 'Отчет.md'}")
