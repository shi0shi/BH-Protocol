# make two fake serial ports that are wired to each other (like a USB cable), print their names, relay bytes
import os, pty, select, sys, tty, time
m1, s1 = pty.openpty(); m2, s2 = pty.openpty()
for fd in (s1, s2, m1, m2): tty.setraw(fd)
print(os.ttyname(s1), os.ttyname(s2), flush=True)
end = time.time() + float(sys.argv[1])
while time.time() < end:
    r, _, _ = select.select([m1, m2], [], [], 0.05)
    for fd in r:
        try: data = os.read(fd, 4096)
        except OSError: continue
        os.write(m2 if fd == m1 else m1, data)
