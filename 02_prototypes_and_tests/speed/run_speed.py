"""python run_speed.py  - downloads zstd and the logs, builds fair_bench, runs it, saves speed_results.txt.
Needs gcc. Close other programs first. To add your own log: python run_speed.py path/to/file.log"""
import glob, os, platform, shutil, subprocess, sys, tarfile, urllib.request

ZSTD = "1.6.0"
SEEN = ["Linux", "Apache", "HDFS", "OpenSSH"]          # BHT was developed on these
UNSEEN = ["Zookeeper", "Proxifier", "HPC", "Mac"]      # it was not: the fairer test
extra = [os.path.abspath(p) for p in sys.argv[1:]]
os.chdir(os.path.dirname(os.path.abspath(__file__)))

def get(url, path):
    if not os.path.exists(path):
        print("downloading", url)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)

src = f"zstd-{ZSTD}"
if not os.path.isdir(src):
    get(f"https://github.com/facebook/zstd/releases/download/v{ZSTD}/{src}.tar.gz", "zstd.tar.gz")
    with tarfile.open("zstd.tar.gz") as t:
        t.extractall(".")
os.makedirs("../logs", exist_ok=True)
for n in SEEN + UNSEEN:
    get(f"https://raw.githubusercontent.com/logpai/loghub/master/{n}/{n}_2k.log", f"../logs/{n}_2k.log")

cc = os.environ.get("CC") or shutil.which("gcc")
if not cc:
    sys.exit("gcc not found")
exe = "fair_bench.exe" if os.name == "nt" else "./fair_bench"
files = [f for d in ("common", "compress", "decompress", "dictBuilder") for f in glob.glob(f"{src}/lib/{d}/*.c")]
files += glob.glob(f"{src}/lib/decompress/*.S")
flags = ["-O3", "-DNDEBUG", "-D__USE_MINGW_ANSI_STDIO=1"]
print("building (about a minute) ...")
subprocess.run([cc, *flags, "-I", f"{src}/lib", "-I", f"{src}/lib/common", "-o", exe, "fair_bench.c", *files,
                *(["-static", "-lpthread"] if os.name == "nt" else [])], check=True)

ver = subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.split("\n")[0]
head = f"{platform.platform()}\nCPU: {platform.processor()}\n{ver}\nflags: {' '.join(flags)}\n"
logs = [f"../logs/{n}_2k.log" for n in SEEN + UNSEEN] + extra
print("running (a few minutes) ...")
r = subprocess.run([exe, *logs], capture_output=True, text=True)
out = head + r.stdout + (f"\nSTOPPED EARLY (exit code {r.returncode})\n" if r.returncode else "")
print(out)
open("speed_results.txt", "w").write(out)
