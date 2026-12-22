"""python compare_uno.py uno_log.csv phone_log.csv  (one check per second)"""
import csv, sys

def load(path):
    return {r["timestamp_ms"]: (r["target_pwm_pct"], r["actual_rpm"]) for r in csv.DictReader(open(path))}

uno, phone = load(sys.argv[1]), load(sys.argv[2])
missing = [t for t in uno if t not in phone]
wrong = [t for t in uno if t in phone and phone[t] != uno[t]]
for t in wrong:
    print(f"WRONG at {t} ms: Uno {uno[t]} phone {phone[t]}")
print(f"Uno records {len(uno)}, match {len(uno) - len(missing) - len(wrong)}, missing {len(missing)}, wrong {len(wrong)}")
