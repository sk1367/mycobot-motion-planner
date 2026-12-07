# Original group script, as submitted in February 2026 (UCL group project, Project 3).
# Author: Solomon Kashif (team lead).
# Kept unchanged for reference. The rewritten version lives in src/cobot/.
# Runs only on the myCobot 320 Pi itself (serial port /dev/ttyAMA0).

from pymycobot.mycobot import MyCobot
from pymycobot import PI_PORT, PI_BAUD
import time

mc = MyCobot("/dev/ttyAMA0", 1000000)
time.sleep(1)

HOME   = [0, 0, 0, 0, 0, 0]
PICK   = [-158.2, -101.77, 12.39, 1.4, -8.78, -23.2]
POS_A  = [-30, -10, 30, 0, 50, 0]
POS_B  = [30, -10, 30, 0, 50, 0]

SAFE_Z = 140
STEP = 10
SPEED = 60

def grip(close):
    mc.set_gripper_state(1 if close else 0, 50)
    time.sleep(2)

def step_line(start, end, step=10):
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dz = end[2] - start[2]
    n = max(1, int(max(abs(dx), abs(dy), abs(dz)) / step))

    for i in range(1, n + 1):
        t = i / n
        p = [
            start[0] + dx * t,
            start[1] + dy * t,
            start[2] + dz * t,
            end[3], end[4], end[5]
        ]
        mc.send_coords(p, SPEED, 1)
        time.sleep(0.1)

def go_safe(current, target):
    up_current = [current[0], current[1], SAFE_Z, target[3], target[4], target[5]]
    up_target  = [target[0], target[1], SAFE_Z, target[3], target[4], target[5]]

    step_line(current, up_current, STEP)
    step_line(up_current, up_target, STEP)
    step_line(up_target, target, STEP)

choice = input("Send item to position A or B? ").strip().upper()
cycles = int(input("How many cycles?: ").strip())
target = POS_A if choice == "A" else POS_B

grip(False)

cur = mc.get_coords() or HOME
go_safe(cur, HOME)
cur = HOME

for i in range(cycles):
    print(f"Cycle {i+1}/{cycles}")

    go_safe(cur, PICK)
    cur = PICK
    grip(True)

    go_safe(cur, target)
    cur = target
    grip(False)

    go_safe(cur, HOME)
    cur = HOME

print("Task complete!")
