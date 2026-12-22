"""python dump_uno.py COM3  ->  uno_log.csv"""
import sys, time, serial

with serial.Serial(sys.argv[1], 115200, timeout=5) as ser, open("uno_log.csv", "w") as f:
    time.sleep(2)
    ser.reset_input_buffer()
    ser.write(b"D")
    while True:
        line = ser.readline().decode(errors="ignore").strip()
        if not line or line == "END":
            break
        f.write(line + "\n")
print("saved uno_log.csv")
