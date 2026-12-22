"""python verify.py ground_truth.csv phone_log.csv"""
import csv, struct, sys, zlib

def main(truth_path, phone_path):
    truth = {int(r["timestamp_ms"]): (int(r["target_pwm_pct"]), int(r["actual_rpm"]))
             for r in csv.DictReader(open(truth_path))}
    rows = list(csv.DictReader(open(phone_path)))
    got, rejected, unmatched = {}, 0, 0
    for r in rows:
        if r["timestamp_ms"] == "":
            rejected += 1
        elif int(r["timestamp_ms"]) not in truth:
            unmatched += 1
        else:
            got[int(r["timestamp_ms"])] = (int(r["target_pwm_pct"]), int(r["actual_rpm"]))
    n = len(truth)
    if not n:
        sys.exit("ground truth is empty")
    exact = sum(got[t] == truth[t] for t in got)
    errs = [abs(got[t][1] - truth[t][1]) for t in got]
    print(f"sent {n}, arrived {len(rows)}, packet loss {max(0, n - len(rows)) / n:.2%}")
    print(f"rejected by decoder {rejected}, damaged timestamp {unmatched}")
    print(f"exact match: {exact / n:.2%} of sent")
    print(f"SILENTLY WRONG values: {len(got) - exact + unmatched}")
    print(f"max RPM error: {max(errs, default='n/a')}")
    if rows:
        csv_b = sum(len(f"{t},{p},{r}\n") for t, (p, r) in truth.items()) / n
        z = sum(len(zlib.compress(f"{t},{p},{r}".encode())) for t, (p, r) in truth.items()) / n
        wire = sum(int(r["bytes"]) for r in rows) / len(rows)
        print(f"bytes/record: yours {wire:.2f} | binary {struct.calcsize('<IBH')} | CSV {csv_b:.2f} | zlib {z:.2f}")
        print(f"ratio vs CSV: {csv_b / wire:.2f}x")

if __name__ == "__main__":
    main(*sys.argv[1:3])
