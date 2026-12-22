# Wiring (USB and battery unplugged while wiring)
First remove the jumpers already in the Uno's digital pins.

| Fan pin | Job | Goes to |
|---|---|---|
| 1 | GND | breadboard (-) rail |
| 2 | +12V | breadboard (+) rail (9V battery +) |
| 3 | Tach | Uno D2 |
| 4 | PWM | Uno D9 |

Battery (-) goes to the (-) rail. Uno GND goes to the (-) rail. Battery (+) goes ONLY to the (+) rail, never to the Uno.

The 1-4 order is the standard PC fan order. Your wires are all black, so CONFIRM it for this connector before powering.

# Multimeter check (DC volts, black probe on the (-) rail)
Connect pins 1 and 2 to the battery. Leave pins 3 and 4 disconnected from the Uno.
- Tach (pin 3): should read about 0 V. Near 9 V means do NOT connect it.
- PWM (pin 4): should read 5.25 V or less.
Disconnect the battery, then connect D2 and D9.

# Run
1. Upload fan_telemetry/fan_telemetry.ino. Close Serial Monitor.
2. Phone (Pydroid 3 or Termux): copy phone_receiver.py and bh_codec.py, run phone_receiver.py.
3. Laptop: pip install pyserial, then: python bridge.py --port COM3 --dest PHONE_IP
   Add --bitflip-rate 0.001 to simulate corruption.
4. Copy phone_log.csv to the laptop: python verify.py ground_truth.csv phone_log.csv

# Uno truth log
After a run: python dump_uno.py COM3, then python compare_uno.py uno_log.csv phone_log.csv
A new run overwrites the Uno log.

# Smart silence test (replay, no phone needed)
python silence_test.py ground_truth.csv --loss 0.05

# Prediction library
Record two runs with different seeds (rename ground_truth.csv after each), then:
python predict.py calibration.csv test.csv --loss 0.05

# Packet reader
python bh_dump.py <packet as hex>
