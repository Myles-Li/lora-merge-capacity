"""Run this from the repository root. Each child runs alone."""
import os
import time
import subprocess
import sys
import psutil


def run(*args):
    start = time.perf_counter()
    child = subprocess.Popen([sys.executable, "-B", *args])
    proc = psutil.Process(child.pid)
    peak = 0
    while child.poll() is None:
        try:
            peak = max(peak, sum(p.memory_info().rss for p in [proc]+proc.children(recursive=True)))
        except psutil.NoSuchProcess:
            break
        time.sleep(.02)
    if child.wait() != 0:
        raise SystemExit("failed " + args[0])
    print(args[0], "seconds", round(time.perf_counter()-start,3),
          "sampled peak MiB", round(peak / 2**20,1), flush=True)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    run("check.py", "example.json", "example-report.json")
    run("tests.py")
    run("replay.py")
    run("digits_demo.py")
