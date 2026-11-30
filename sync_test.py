"""
Timing check: proves the PPG band and the laptop clock line up.

Wear the PPG band on the hand you click with. Start the PPG File Log, run this,
then click the mouse firmly 10 times, about 3 seconds apart (each click jolts the
wrist, which shows up as a spike in the band's accelerometer).
Close the window (or press ESC) when done.

Output: sync_test_<time>.csv with the laptop time of every click. Compare it with
the accelerometer spikes in the PPG file - the gap between them is the delay.
"""

import csv
import datetime as dt
import os
import time

import pygame

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    name = os.path.join(HERE, f"sync_test_{dt.datetime.now():%Y%m%d_%H%M%S}.csv")
    pygame.init()
    s = pygame.display.set_mode((700, 300))
    pygame.display.set_caption("Sync test - click 10 times, ~3 s apart")
    font = pygame.font.SysFont(None, 36)
    n = 0
    with open(name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["host_time_ms", "host_time_local", "click"])
        running = True
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    running = False
                if ev.type == pygame.MOUSEBUTTONDOWN:
                    t = time.time() * 1000
                    n += 1
                    w.writerow([f"{t:.1f}", dt.datetime.fromtimestamp(t / 1000).strftime("%H:%M:%S.%f")[:-3], n])
                    f.flush()
            s.fill((60, 60, 60))
            s.blit(font.render(f"Clicks: {n} / 10   (ESC to finish)", True, (220, 220, 220)), (150, 130))
            pygame.display.flip()
            time.sleep(0.005)
    pygame.quit()
    print(f"Saved {n} clicks to {name}")


if __name__ == "__main__":
    main()
