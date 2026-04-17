import binascii
import os
import time

import serial


os.system("sh ./stop_sys_ttyPS0.sh 2>/dev/null")
time.sleep(0.5)


def crc_calculate(package):
    """计算串口协议使用的 CRC 校验码。"""
    crc = 0
    for hex_data in package:
        b2 = hex_data.to_bytes(1, byteorder="little")
        crc = binascii.crc_hqx(b2, crc)
    return [(crc >> 8), (crc & 255)]


def cmd2data(cmd):
    """将动作字符串转换为串口发送数据。"""
    cnt = 0
    cmd_list = []
    for ch in cmd:
        cnt += 1
        cmd_list.append(ord(ch))
    cmd_list = [0xFF, 0xFF] + [(cnt + 5) >> 8, (cnt + 5) & 255] + [0x01, (cnt + 1) & 255, 0x03] + cmd_list
    return cmd_list + crc_calculate(cmd_list)


def wait_req(timeout=5):
    """等待机器人发送 REQ 信号。"""
    try:
        ser = serial.Serial("/dev/ttyPS0", 9600, timeout=timeout)
        while True:
            test_read = ser.read()
            if test_read == b"\xA3":
                print("[robot] 收到 REQ，准备接收命令")
                ser.close()
                return True
    except Exception as exc:
        print(f"[robot] 等待 REQ 失败: {exc}")
    return False


def run_action(cmd):
    """向机器人发送动作命令。"""
    try:
        ser = serial.Serial("/dev/ttyPS0", 9600, timeout=5)
        cnt_err = 0
        while True:
            test_read = ser.read()
            if test_read == b"\xA3" or cnt_err == 50:
                break
            cnt_err += 1

        if cnt_err == 50:
            print(f"[robot] 动作 {cmd} 发送失败：未收到 REQ")
            ser.close()
            return False

        ser.write(cmd2data(cmd))
        print(f"[robot] 执行动作: {cmd}")
        ser.close()
        return True
    except Exception as exc:
        print(f"[robot] 动作 {cmd} 发送异常: {exc}")
        return False


def run_action_and_wait(cmd, wait_time=1.5):
    """执行动作并等待指定时间。"""
    success = run_action(cmd)
    if success:
        time.sleep(wait_time)
    return success


def init_robot():
    """初始化机器人，发送站立命令。"""
    print("[robot] 初始化中...")
    run_action("Stand")
    time.sleep(1.0)
    print("[robot] 初始化完成")


class RobotActions:
    """机器人动作库，封装常用动作。"""

    STEP_FORWARD_10 = "Forwalk05"
    STEP_FORWARD_2 = "Forwalk02"
    STEP_FORWARD_1 = "Forwalk01"
    STEP_FORWARD_MIN = "Forwalk00"

    STEP_BACK_1 = "Back1Run"

    TURN_LEFT_2DEG = "turn001L"
    TURN_LEFT_5DEG = "turn003L"
    TURN_LEFT_10DEG = "turn005L"
    TURN_LEFT_20DEG = "turn010L"

    TURN_RIGHT_2DEG = "turn001R"
    TURN_RIGHT_5DEG = "turn003R"
    TURN_RIGHT_10DEG = "turn005R"
    TURN_RIGHT_20DEG = "turn010R"

    SIDE_LEFT = "Left02move"
    SIDE_RIGHT = "Right02move"
    HEAD_TURN_RIGHT = "HeadTurn010"
    HEAD_TURN_FRONT = "HeadTurnMM"
    HEAD_TURN_LEFT = "HeadTurn190"

    STAND = "Stand"

    FAST_FORWARD_4 = "fastForward04"
    FAST_FORWARD_6 = "fastForward06"
    FAST_FORWARD_8 = "fastForward07"

    @staticmethod
    def stand():
        return run_action_and_wait(RobotActions.STAND, wait_time=1.0)

    @staticmethod
    def forward(steps=1, use_fast=False):
        if use_fast:
            if steps >= 8:
                run_action_and_wait(RobotActions.FAST_FORWARD_8, wait_time=2.0)
            elif steps >= 6:
                run_action_and_wait(RobotActions.FAST_FORWARD_6, wait_time=1.8)
            else:
                run_action_and_wait(RobotActions.FAST_FORWARD_4, wait_time=1.5)
            return

        if steps >= 10:
            run_action_and_wait(RobotActions.STEP_FORWARD_10, wait_time=2.5)
        elif steps >= 2:
            run_action_and_wait(RobotActions.STEP_FORWARD_2, wait_time=1.5)
        elif steps >= 1:
            run_action_and_wait(RobotActions.STEP_FORWARD_1, wait_time=1.0)
        else:
            run_action_and_wait(RobotActions.STEP_FORWARD_MIN, wait_time=0.8)

    @staticmethod
    def backward(steps=1):
        for _ in range(steps):
            run_action_and_wait(RobotActions.STEP_BACK_1, wait_time=1.5)

    @staticmethod
    def turn_left(angle_deg):
        if angle_deg <= 2:
            run_action_and_wait(RobotActions.TURN_LEFT_2DEG, wait_time=0.8)
        elif angle_deg <= 5:
            run_action_and_wait(RobotActions.TURN_LEFT_5DEG, wait_time=0.8)
        elif angle_deg <= 10:
            run_action_and_wait(RobotActions.TURN_LEFT_10DEG, wait_time=0.8)
        else:
            run_action_and_wait(RobotActions.TURN_LEFT_20DEG, wait_time=0.8)

    @staticmethod
    def turn_right(angle_deg):
        if angle_deg <= 2:
            run_action_and_wait(RobotActions.TURN_RIGHT_2DEG, wait_time=0.8)
        elif angle_deg <= 5:
            run_action_and_wait(RobotActions.TURN_RIGHT_5DEG, wait_time=0.8)
        elif angle_deg <= 10:
            run_action_and_wait(RobotActions.TURN_RIGHT_10DEG, wait_time=0.8)
        else:
            run_action_and_wait(RobotActions.TURN_RIGHT_20DEG, wait_time=0.8)

    @staticmethod
    def turn(angle_deg):
        if angle_deg > 0:
            RobotActions.turn_left(angle_deg)
        elif angle_deg < 0:
            RobotActions.turn_right(-angle_deg)

    @staticmethod
    def side_step(direction, distance=2):
        _ = distance
        if direction == "left":
            run_action_and_wait(RobotActions.SIDE_LEFT, wait_time=1.0)
        else:
            run_action_and_wait(RobotActions.SIDE_RIGHT, wait_time=1.0)

    @staticmethod
    def head_turn_left():
        return run_action_and_wait(RobotActions.HEAD_TURN_LEFT, wait_time=1.2)

    @staticmethod
    def head_turn_right():
        return run_action_and_wait(RobotActions.HEAD_TURN_RIGHT, wait_time=1.2)

    @staticmethod
    def head_turn_front():
        return run_action_and_wait(RobotActions.HEAD_TURN_FRONT, wait_time=1.2)
