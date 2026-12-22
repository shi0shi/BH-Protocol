# scenario: 4 packets/s; leak starts at 3 s; link cut from 8 s to 14 s (no answer to asks); then back.
import sys
sys.path.insert(0, "..")
from bh_uno_sender import Sender, Oxygen
snd, oxy = Sender(), Oxygen()
stream, times = bytearray(), []
for tick in range(1, 4 * 25):
    t = tick * 0.25
    oxy.leak = t >= 3
    o2 = oxy.step(0.25)
    key = tick % 10 == 0 or tick == 1
    if 8 <= t < 14:
        continue
    if t == 14.0:
        key = True                                    # the asks are answered as soon as the link is back
    stream += snd.packet([o2, tick], key)
    times.append((int(t * 1000), len(stream)))
    if t in (2.0, 7.75, 14.0, 20.0):
        print(f"sender: t={t:5.2f}s oxygen {o2/10:.1f}%")
open("stream.bin", "wb").write(stream)
open("times.txt", "w").write("\n".join(f"{a} {b}" for a, b in times))
