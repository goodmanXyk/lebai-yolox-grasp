"""机械臂非阻塞运动封装：连接 / 位姿 / 直线与关节运动 / 夹爪 / 运动状态查询"""

import os
import time

import lebai_sdk

# todo 机械臂参数（加速度/速度沿用旧脚本的设置）
#      IP 可用环境变量覆盖：$env:LEBAI_ROBOT_IP = "192.168.10.89"
robot_ip = os.environ.get("LEBAI_ROBOT_IP", "192.168.10.89")
move_a = 6.0
move_v = 6.0
# 运动轨迹交融半径（米）：连续发多条运动指令时，转角处按这个半径圆滑过渡，
# 避免高速点对点运动在拐点急停急起（机械臂晃动）
move_blend_m = 0.02

# todo 夹爪参数
claw_force = 50.0
claw_open_amplitude = 100.0
claw_close_amplitude = 0.0

# todo 初始点位（基座系 TCP，米 / 弧度）
home_pose = {
    "x": -0.120631, "y": -0.312782, "z": 0.551718,
    "rx": 3.141405, "ry": 0.0, "rz": 0.0,
}

# todo 连接并上使能
lebai_sdk.init()
try:
    import nest_asyncio
    nest_asyncio.apply()
except ImportError:
    pass

lebai = lebai_sdk.connect(robot_ip, False)
if not lebai.is_connected():
    raise RuntimeError(f"机械臂连接失败: {robot_ip}")
lebai.start_sys()
print(f"机械臂已连接，状态: {lebai.get_robot_state()}")


# todo 读当前 TCP 位姿
def get_tcp():
    """返回 dict(x, y, z, rx, ry, rz)，米 / 弧度

    TCP 长度（法兰→指尖）由机器人自己的 TCP 配置决定，代码里不写死：
    本机实测 174 mm（沿法兰 Z、无旋转），旧文档写的 200 mm 是旧配置。
    换夹爪只需改机器人里的 TCP，抓取位姿会自动跟着变。
    """
    return lebai.get_kin_data()["actual_tcp_pose"]


# todo 读夹爪开度
def get_claw_amplitude():
    """夹爪开度：0 = 完全闭合，100 = 完全张开"""
    return float(lebai.get_claw()["amplitude"])


# todo 机械臂是否可运动
def is_ready():
    """IDLE 且可运动返回 True"""
    return bool(lebai.can_move(lebai.get_robot_state()))


# todo 重新上电使能（解除急停）
def start_sys():
    """上电 + 使能，急停后用它恢复"""
    lebai.start_sys()


# todo 重新初始化夹爪（急停后夹爪会掉初始化状态）
def init_claw():
    """用非强制模式初始化夹爪：已初始化过就不动，只是没初始化时补一次"""
    lebai.init_claw(False)


# todo 发起直线运动（不等待）
def move_async(pose, speed_ratio=1.0):
    """发起一次笛卡尔直线运动，立刻返回 motion_id；speed_ratio 用于降速
    注意：movel 只管末端走直线，不管关节怎么转 -> 长途移动容易走到奇异位形、姿态扭曲。
    长途移动请用 movej_async。"""
    return lebai.movel(pose, move_a * speed_ratio, move_v * speed_ratio, None, move_blend_m)


# todo 发起关节空间运动（不等待）
def movej_async(pose, speed_ratio=1.0):
    """发起一次关节空间运动，立刻返回 motion_id
    关节空间自己规划姿态，长途移动用它不会把手腕卷起来，也不容易撞。
    这里 a/v 是关节空间的 rad/s² 和 rad/s。"""
    return lebai.movej(pose, move_a * speed_ratio, move_v * speed_ratio, None, move_blend_m)


# todo 查询运动状态
def motion_done(motion_id):
    """运动完成（FINISHED）返回 True
    注意：SDK 的 get_motion_state 有三种状态：WAIT 排队中 / RUNNING 运动中 / FINISHED 已完成。
    交融串联时第二条指令会处于 WAIT，不能把 WAIT 当成已完成，否则状态机会提前推进。"""
    return lebai.get_motion_state(motion_id) == "FINISHED"


# todo 中断当前运动
def stop_move():
    """立刻停下当前运动（状态机改道/中断用）"""
    lebai.stop_move()


# todo 夹爪控制（不等待，靠轮询开度）
def set_claw(amplitude):
    """设置夹爪开度"""
    lebai.set_claw(claw_force, amplitude)


def claw_open():
    """张开夹爪"""
    set_claw(claw_open_amplitude)


def claw_close():
    """闭合夹爪"""
    set_claw(claw_close_amplitude)


# todo 等待运动结束（阻塞，初始化/收尾用）
def wait_motion(motion_id, timeout=20.0):
    """等运动结束，超时就停下并返回 False"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if motion_done(motion_id):
            return True
        time.sleep(0.02)
    stop_move()
    return False


# todo 阻塞式直线运动
def move_blocking(pose, speed_ratio=1.0):
    """发起运动并等到结束"""
    return wait_motion(move_async(pose, speed_ratio))


# todo 回初始点
def go_home():
    """回初始点位（阻塞）"""
    return move_blocking(home_pose)
