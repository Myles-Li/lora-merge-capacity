"""Reproduce the extension. Optional argument names a new directory for evidence."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def reproduce(path):
    if path.exists():
        raise FileExistsError("choose a new directory")
    work = Path(__file__).resolve().parent
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1")
    def run(*args, quiet=False):
        subprocess.run([sys.executable, "-B", *args], cwd=work, env=env,
                       stdout=subprocess.DEVNULL if quiet else None, check=True)

    run("test_decisions.py")
    print("Rebuilding scores, regions and reversal witnesses...", flush=True)
    run("audit_digits.py", "--save", str(path), quiet=True)
    run("recheck_decisions.py", str(path))
    result = json.loads((path/"summary.json").read_text(encoding="utf8"))
    print("budget | held-out: fixed, variable, open, retained, require rank, lost, corrected")
    expected = {"2":[176,42,323,164,137,124,15], "3":[74,181,286,72,14,122,14],
                "4":[162,203,176,146,6,120,15]}
    for b,row in expected.items():
        def both(table, field):
            return sum(table[t+"_held"][field] for t in ("even","odd"))
        u = result["uniform"][b]
        m = result["methods"]["certificate"+b]
        v = [both(u,k) for k in ("robust","demonstrated")]
        v += [both(u,"n")-sum(v),both(u,"retain"),both(u,"rank_needed"),
              both(m,"lost"),both(m,"fixed")]
        print(b, "|", *v)
        if row != v:
            raise RuntimeError("counts differ from the note. Inspect platform and saved witnesses.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with TemporaryDirectory() as tmp:
            reproduce(Path(tmp).resolve()/"audit")
    elif len(sys.argv) == 2:
        reproduce(Path(sys.argv[1]).resolve())
    else:
        raise SystemExit("usage: python reproduce_decisions.py [NEW_DIRECTORY]")
