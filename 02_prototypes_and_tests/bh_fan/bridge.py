"""Laptop: Arduino serial -> ground_truth.csv -> BH encode -> UDP.  Needs: pip install pyserial"""
import argparse, csv, random, socket, time
from bh_codec import encode_bh

def flip_bits(data, rate, rng):
    out = bytearray(data)
    for i in range(len(out) * 8):
        if rng.random() < rate:
            out[i // 8] ^= 1 << (i % 8)
    return bytes(out)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True, help="e.g. COM3 or /dev/ttyUSB0")
    p.add_argument("--seed", type=int, default=404)
    p.add_argument("--seconds", type=int, default=120)
    p.add_argument("--dest", nargs="+", default=["255.255.255.255"], help="phone IP(s) or broadcast")
    p.add_argument("--udp-port", type=int, default=5005)
    p.add_argument("--bitflip-rate", type=float, default=0.0, help="per-bit probability, e.g. 0.001")
    a = p.parse_args()

    import serial
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    rng = random.Random(a.seed)
    with serial.Serial(a.port, 115200, timeout=5) as ser, open("ground_truth.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["timestamp_ms", "target_pwm_pct", "actual_rpm"])
        time.sleep(2)  # Uno resets when the port opens
        ser.reset_input_buffer()
        ser.write(f"G{a.seed},{a.seconds}\n".encode())
        while True:
            line = ser.readline().decode(errors="ignore").strip()
            if line == "END":
                break
            if not line:
                print("No data from Arduino"); break
            try:
                rec = tuple(int(x) for x in line.split(","))
                assert len(rec) == 3
            except (ValueError, AssertionError):
                continue
            log.writerow(rec); f.flush()
            payload = flip_bits(encode_bh(rec), a.bitflip_rate, rng)
            for host in a.dest:
                sock.sendto(payload, (host, a.udp_port))
            print(rec, len(payload), "B")

if __name__ == "__main__":
    main()
