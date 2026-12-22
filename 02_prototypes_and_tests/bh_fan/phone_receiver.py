"""Phone: UDP -> BH decode -> phone_log.csv. Start before bridge.py. Stop with Ctrl+C."""
import csv, socket
from bh_codec import decode_bh

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("", 5005))
with open("phone_log.csv", "w", newline="") as f:
    log = csv.writer(f)
    log.writerow(["timestamp_ms", "target_pwm_pct", "actual_rpm", "bytes"])
    print("Listening on UDP 5005")
    while True:
        data, _ = sock.recvfrom(2048)
        try:
            row = list(decode_bh(data))
        except Exception:
            row = ["", "", ""]  # arrived but rejected
        log.writerow(row + [len(data)]); f.flush()
        print(row)
