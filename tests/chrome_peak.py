"""Sample only the test Chrome process tree until the parent closes stdin."""
import sys
import threading
import psutil

root = psutil.Process(int(sys.argv[1]))
stop = threading.Event()


def finish():
    sys.stdin.readline()
    stop.set()


threading.Thread(target=finish,daemon=True).start()
samples = []
while not stop.is_set():
    total = 0
    for process in [root, *root.children(recursive=True)]:
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    samples.append(total)
    if len(samples)==1:
        print('ready',flush=True)
    stop.wait(.05)
print('Chrome tree RSS in MB, baseline / peak / increase / sample count',
      round(samples[0]/1e6,1), round(max(samples)/1e6,1),
      round((max(samples)-samples[0])/1e6,1), len(samples))
