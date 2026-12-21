"""抓取状态机：安全 Z 高走低降 + 放置位经初始点回桌面

被 detect_service.py 的推理循环每帧调用一次 update()。
状态流转（按现场要求）：
    IDLE ──目标静止 0.8s──> DESCEND -> CLOSE -> PLACE_MOVE
         -> PLACE_OPEN（张开夹爪）
         -> GO_HOME 回初始点（放置位直连桌面会撞急停，必经初始点中转）
         -> IDLE 再选下一个目标

连续动作用交融半径（robot.move_blend_m）串起来，转角圆滑过渡、不顿挫：
    · 去抓：飞到目标正上方（movej）→ 垂直下探（movel）两段连发
    · 放完：抬起（movel）→ 去放置位（movej）两段连发

安全约定：
    · 平移在安全 Z 上进行，只有目标正上方才允许垂直下探
    · 启动/复位时若低于安全 Z，先垂直抬起再回初始点
"""

import math
import time

import numpy as np

import robot

# todo 坐标与安全参数
safe_z_mm = 140.0            # 安全 Z（基座系）：台面 z≈-10mm，往上 150mm 就是 140mm
grasp_offset_mm = 0.0        # 全局：抓取点在掩码中心基础上再往下压多少
move_timeout_s = 20.0        # 单次运动超时

# todo 每类抓取高度微调（正数 = 抬高，负数 = 下压）
# 都是夹爪的问题：这几类物体下探太深指尖容易顶到桌面 -> 触发机械臂急停
class_grasp_offset_mm = {
    "remote": 5.0,
    "screwdriver": 10.0,     # 螺丝刀再多抬 5mm
    "plug": 10.0,            # plug 下探太低（z=6.7）会擦桌面触发急停，也多抬 5mm
}

# todo 初始点位（基座系 TCP，米 / 弧度）
home_pose = {
    "x": -0.120631, "y": -0.312782, "z": 0.551718,
    "rx": 3.141405, "ry": 0.0, "rz": 0.0,
}

# todo 放置点位（2026-12-11 手动示教记录，相机视野外）
place_pose = {
    "x": -0.695429, "y": -0.017924, "z": 0.200994,
    "rx": 3.141484, "ry": 0.000072, "rz": -1.570601,
}

# todo 抓取前的静止确认（物体刚放进画面时还在动，要等它停稳）
settle_hold_s = 0.8          # 目标位置连续稳定这么久才开始抓
settle_tolerance_mm = 8.0    # 相邻两帧允许的最大位移

# todo 夹爪参数
claw_settle_s = 1.0          # 夹爪动作等待（实测行程 0.9~1.0s）
claw_release_s = 0.25        # 放置时只等手指松开这么多，剩下的张开和运动重叠
claw_grip_threshold = 2.0    # 闭合后开度小于这个认为是夹空（螺丝刀很细，夹住也有 5 左右）

# todo 模式
dry_run = False              # True 只打日志不动机械臂；False = 真机

# todo 状态机变量
state = "IDLE"
state_since = 0.0
auto_grasp = False           # 是否自动抓取（页面上开关）
message = "等待开始"
motion_id = None
motion_started = 0.0
target = None                # 当前目标快照
cycle_count = 0              # 已完成抓取次数
claw_deadline = 0.0
settle_ref = None            # 上一帧的目标位置（静止确认用）
settle_since = 0.0           # 目标从什么时候开始保持不动


# todo ZYX 欧拉角 <-> 旋转矩阵
def euler_to_rotation(rx, ry, rz):
    """ZYX 欧拉角 -> 3x3 旋转矩阵"""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rot_z @ rot_y @ rot_x


def rotation_to_euler(rotation):
    """3x3 旋转矩阵 -> ZYX 欧拉角"""
    ry = math.asin(max(-1.0, min(1.0, -rotation[2, 0])))
    rx = math.atan2(rotation[2, 1], rotation[2, 2])
    rz = math.atan2(rotation[1, 0], rotation[0, 0])
    return rx, ry, rz


# todo 由目标长边方向算夹爪朝向（工具 X 垂直于长边）
def tool_rotation_for_yaw(long_dir_base, current_tcp):
    """返回 (rx, ry, rz)：工具 Z 朝下，工具 X 垂直于物体长边"""
    long_dir = np.array([long_dir_base[0], long_dir_base[1], 0.0])
    if np.linalg.norm(long_dir) < 1e-9:
        long_dir = np.array([1.0, 0.0, 0.0])
    long_dir = long_dir / np.linalg.norm(long_dir)
    perpendicular = np.array([long_dir[1], -long_dir[0], 0.0])
    candidates = [perpendicular, -perpendicular]

    rotation_current = euler_to_rotation(current_tcp["rx"], current_tcp["ry"], current_tcp["rz"])
    tool_x_current = rotation_current[:, 0].copy()
    tool_x_current[2] = 0.0
    if np.linalg.norm(tool_x_current) < 1e-9:
        tool_x_current = np.array([1.0, 0.0, 0.0])
    tool_x_current = tool_x_current / np.linalg.norm(tool_x_current)

    tool_x = max(candidates, key=lambda d: float(d @ tool_x_current))
    tool_z = np.array([0.0, 0.0, -1.0])
    tool_y = np.cross(tool_z, tool_x)
    return rotation_to_euler(np.column_stack([tool_x, tool_y, tool_z]))


# todo 由识别目标生成状态机用的快照
def make_snapshot(detected, T_base_cam):
    """算出目标的基座系位置和朝向"""
    x = float(detected["base_xyz_mm"][0])
    y = float(detected["base_xyz_mm"][1])
    # 全局下压量 + 该类别自己的抬高量（remote 抬高 5mm，避免顶到桌面触发急停）
    z = (float(detected["base_xyz_mm"][2]) - grasp_offset_mm
         + class_grasp_offset_mm.get(detected["class_name"], 0.0))

    current_tcp = robot.get_tcp()
    pose = {
        "x": x / 1000.0, "y": y / 1000.0, "z": z / 1000.0,
        "rx": current_tcp["rx"], "ry": current_tcp["ry"], "rz": current_tcp["rz"],
    }
    # 角度稳定才转夹爪；近正方形物体（插头）保持当前朝向
    if detected.get("yaw_usable"):
        yaw_rad = math.radians(detected["yaw_deg"])
        long_dir_cam = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0])
        long_dir_base = T_base_cam[:3, :3] @ long_dir_cam
        rx, ry, rz = tool_rotation_for_yaw(long_dir_base, current_tcp)
        pose["rx"], pose["ry"], pose["rz"] = rx, ry, rz

    return {"class_name": detected["class_name"], "x": x, "y": y, "z": z,
            "pose": pose, "yaw_deg": detected["yaw_deg"],
            "yaw_usable": detected.get("yaw_usable", False)}


# todo 两点水平距离
def distance_mm(a, b):
    """两个快照的水平距离（只用 x, y）"""
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


# todo 保持朝向抬到安全 Z
def pose_at_safe_z(snapshot):
    """把快照的位姿抬到安全 Z"""
    pose = dict(snapshot["pose"])
    pose["z"] = safe_z_mm / 1000.0
    return pose


# todo 状态切换
def set_state(new_state, note=""):
    """切换状态并记录日志"""
    global state, state_since, message
    state = new_state
    state_since = time.time()
    message = note if note else new_state
    print(f"  [抓取] {new_state}  {note}")


# todo 运动/夹爪的演练包装
def act_move(pose, speed_ratio=1.0):
    """发起直线运动；演练模式打印目标点并返回假 motion_id"""
    if dry_run:
        print(f"    [演练] movel -> ({pose['x'] * 1000:.0f}, {pose['y'] * 1000:.0f}, "
              f"{pose['z'] * 1000:.0f}) mm  rx={pose['rx']:.2f} rz={pose['rz']:.2f}")
        return -1
    return robot.move_async(pose, speed_ratio)


def act_movej(pose, speed_ratio=1.0):
    """发起关节空间运动（长途移动用）；演练模式只打印"""
    if dry_run:
        print(f"    [演练] movej -> ({pose['x'] * 1000:.0f}, {pose['y'] * 1000:.0f}, "
              f"{pose['z'] * 1000:.0f}) mm  rx={pose['rx']:.2f} rz={pose['rz']:.2f}")
        return -1
    return robot.movej_async(pose, speed_ratio)


def act_motion_done(motion_id):
    """运动是否结束"""
    if dry_run:
        return True
    return robot.motion_done(motion_id)


def act_stop():
    """中断运动"""
    if not dry_run:
        robot.stop_move()


def act_claw_close():
    """闭合夹爪"""
    if dry_run:
        print("    [演练] 闭合夹爪")
        return
    robot.claw_close()


def act_claw_open():
    """张开夹爪"""
    if dry_run:
        print("    [演练] 张开夹爪")
        return
    robot.claw_open()


def act_claw_amplitude():
    """读夹爪开度；演练模式假装夹住了"""
    if dry_run:
        return 45.0
    return robot.get_claw_amplitude()


# todo 复位到 IDLE
def reset(note="已复位"):
    """回到 IDLE，清掉运动状态"""
    global target, motion_id, message
    target = None
    motion_id = None
    if state != "IDLE":
        set_state("IDLE", note)
    else:
        message = note


# todo 开始/停止自动抓取
def start(T_base_cam=None):
    """打开自动抓取。启动前先把机械臂放回初始点，
    避免在上次急停留下的异常姿态上直接发运动指令（会撞桌面）。"""
    global auto_grasp

    # 已经在跑就不许再点：否则会把正在进行的抓取强行 reset + 拉回初始点，
    # 机械臂离开目标位置后夹爪闭合必然夹空。
    if auto_grasp:
        print("[抓取] 已经在运行，忽略重复的启动请求")
        return False

    reset("准备开始")
    if not dry_run:
        # 机械臂跑过抓取后可能停在任意姿态，甚至低于桌面（z < 安全 Z）
        t = robot.get_tcp()
        if t["z"] * 1000 < safe_z_mm:
            # 先垂直抬到安全高度：直线向上是脱离桌面唯一安全的方式
            up = {"x": t["x"], "y": t["y"], "z": safe_z_mm / 1000.0,
                  "rx": t["rx"], "ry": t["ry"], "rz": t["rz"]}
            print(f"  [抓取] 机械臂在低位(z={t['z'] * 1000:.0f}mm)，先垂直抬到安全 Z")
            robot.wait_motion(robot.move_async(up), timeout=20)
        # 再从当前姿态用关节空间回到初始点（直线运动在手缠死的姿态下会拖过桌面）
        print("  [抓取] 回初始点后再开始")
        robot.wait_motion(robot.movej_async(home_pose), timeout=25)
        robot.claw_open()
        time.sleep(claw_settle_s)

    auto_grasp = True
    print("[抓取] 自动抓取已开启" + ("（演练模式）" if dry_run else ""))
    return True


def stop():
    """关闭自动抓取并停下机械臂"""
    global auto_grasp
    auto_grasp = False
    if motion_id is not None:
        robot.stop_move()
    if state != "IDLE":
        reset("自动抓取已停止")
    print("[抓取] 自动抓取已关闭")
    return True


# todo 查询状态（给网页用）
def get_status():
    """返回状态机状态字典"""
    return {
        "auto_grasp": auto_grasp,
        "dry_run": dry_run,
        "state": state,
        "message": message,
        "target_class": target["class_name"] if target else None,
        "target_xy_mm": [round(target["x"], 1), round(target["y"], 1)] if target else None,
        "target_z_mm": round(target["z"], 1) if target else None,
        "cycle_count": cycle_count,
    }


# todo 开始抓一个目标（从任何位置直接过去）
def begin_approach(detected, T_base_cam):
    """记录目标位姿，然后直接从当前位置在安全 Z 上飞向它。
    位姿只记录这一次，之后抓取全程不再看识别结果。"""
    global target, motion_id, motion_started

    # 上一次抓完夹爪可能是闭合的，闭着夹爪飞过去会撞到物体 -> 先张开（异步，边飞边开）
    act_claw_open()

    target = make_snapshot(detected, T_base_cam)
    # 从当前位置长途飞到目标正上方（movej），紧接着垂直下探（movel）。
    # 两段连着发，靠交融半径让安全 Z 处的转角圆滑过渡，不用在拐点急停。
    act_movej(pose_at_safe_z(target))
    motion_id = act_move(target["pose"])
    motion_started = time.time()
    print(f"  [抓取] 记录目标位姿 {target['class_name']} "
          f"({target['x']:.0f}, {target['y']:.0f}, {target['z']:.1f}) mm  yaw={target['yaw_deg']:.0f}°")
    set_state("DESCEND", f"去抓 {target['class_name']} "
                         f"({target['x']:.0f}, {target['y']:.0f}) 下探 z={target['z']:.1f}mm")


# todo 复位：重新上电使能 + 抬离桌面 + 回初始点 + 张开夹爪
def reset_robot():
    """急停/卡住之后用这个按钮恢复。返回是否成功"""
    print("  [复位] 开始复位机械臂 ...")

    # ① 重新上电使能（解除急停）
    try:
        robot.start_sys()
        print(f"  [复位] 上电使能完成，状态: {robot.lebai.get_robot_state()}")
    except Exception as e:
        print(f"  [复位] 上电失败: {e}")
        return False

    # ② 如果在低位，先垂直抬到安全 Z（直线向上是脱离桌面唯一安全的方式）
    t = robot.get_tcp()
    if t["z"] * 1000 < safe_z_mm:
        up = {"x": t["x"], "y": t["y"], "z": safe_z_mm / 1000.0,
              "rx": t["rx"], "ry": t["ry"], "rz": t["rz"]}
        print(f"  [复位] 当前在低位(z={t['z'] * 1000:.0f}mm)，先垂直抬到 {safe_z_mm:.0f}mm")
        if not robot.wait_motion(robot.move_async(up), timeout=20):
            print("  [复位] 抬起超时")
            return False

    # ③ 关节空间回初始点
    print("  [复位] 回初始点 ...")
    if not robot.wait_motion(robot.movej_async(home_pose), timeout=25):
        print("  [复位] 回初始点超时")
        return False

    # ④ 张开夹爪；急停后夹爪可能掉了初始化，补一次再开
    try:
        robot.claw_open()
    except Exception as e:
        print(f"  [复位] 直接开夹爪失败({e})，先初始化夹爪")
        try:
            robot.init_claw()
            time.sleep(claw_settle_s + 0.5)
            robot.claw_open()
        except Exception as e2:
            print(f"  [复位] 夹爪初始化/张开仍失败: {e2}")
    time.sleep(claw_settle_s)

    reset("已复位：回初始点")
    t = robot.get_tcp()
    print(f"  [复位] 完成，TCP=({t['x'] * 1000:.0f}, {t['y'] * 1000:.0f}, {t['z'] * 1000:.0f}) mm"
          f"  状态={robot.lebai.get_robot_state()}")
    return True


# todo 每帧跟踪目标是否静止（不管自动抓取开没开都一直记录，
#      这样画面里本来就摆着的物体不用重新等 0.8 秒）
def track_settle(detected_target):
    """更新 settle_ref / settle_since"""
    global settle_ref, settle_since

    if detected_target is None or not detected_target.get("base_xyz_mm"):
        settle_ref = None
        settle_since = 0.0
        return

    position = (float(detected_target["base_xyz_mm"][0]),
                float(detected_target["base_xyz_mm"][1]))
    if settle_ref is None:
        settle_ref = position
        settle_since = time.time()
        return

    moved = math.hypot(position[0] - settle_ref[0], position[1] - settle_ref[1])
    if moved > settle_tolerance_mm:
        settle_since = time.time()      # 动了就重新计时
    settle_ref = position


# todo 目标已经静止了多久（秒）
def settled_seconds():
    """还没开始计时返回 0"""
    if settle_since <= 0.0:
        return 0.0
    return time.time() - settle_since


# todo 每帧推进状态机
def update(detected_target, T_base_cam, objects):
    """detect_service 每帧调用一次
    detected_target: 当前锁定的目标识别结果（可能为 None）
    objects: 本帧所有识别到的物体（用来判断"画面里还有没有东西"）

    注意：一旦触发抓取（飞到目标正上方 + 下探），就完全不再看识别结果。
    机械臂进入画面后会干扰分割，用它的结果反而把位姿和角度算歪 —— 所以
    抓取全程使用触发瞬间记录的位姿（中途不再看识别），抓空了就回 IDLE 重新来。
    """
    global target, motion_id, motion_started, claw_deadline, cycle_count

    # 一直跟踪静止状态（不受自动抓取开关影响），画面里本来就放着的物体不用重新等
    track_settle(detected_target)

    if not auto_grasp:
        return

    # 只有 ESTOP/COLLISION 才停；IDLE 和 MOVING 都是正常状态
    robot_state = robot.lebai.get_robot_state()
    if robot_state not in ("IDLE", "MOVING"):
        print(f"  [抓取] 机械臂状态异常: {robot_state}，自动停止")
        stop()
        return

    # ---------- IDLE：等目标静止下来再开始抓 ----------
    if state == "IDLE":
        if detected_target is None or not detected_target.get("base_xyz_mm"):
            return
        # 还在动就继续等，别刚进画面就冲过去；已经停稳很久的直接抓
        held = settled_seconds()
        if held < settle_hold_s:
            message = f"等目标静止 {held:.1f}/{settle_hold_s:.1f} 秒"
            return
        begin_approach(detected_target, T_base_cam)
        return

    # ---------- GO_HOME：回初始点 ----------
    if state == "GO_HOME":
        if motion_id is None:
            motion_id = act_movej(home_pose)
            motion_started = time.time()
            return
        if act_motion_done(motion_id):
            motion_id = None
            reset("已回初始点")
        elif time.time() - motion_started > move_timeout_s:
            act_stop()
            motion_id = None
            reset("回初始点超时")
        return

    # ---------- DESCEND：垂直下探 ----------
    if state == "DESCEND":
        if motion_id is None:
            return
        if act_motion_done(motion_id):
            motion_id = None
            act_claw_close()
            claw_deadline = time.time() + claw_settle_s
            set_state("CLOSE", "闭合夹爪")
        elif time.time() - motion_started > move_timeout_s:
            act_stop()
            motion_id = None
            reset("DESCEND 超时")
        return

    # ---------- CLOSE：判断夹到没有 ----------
    if state == "CLOSE":
        if time.time() < claw_deadline:
            return
        # 读闭合后的开度判断夹没夹到。
        # 夹爪反馈可能读到闭合途中的值，所以小于阈值时隔 0.15s 再读一次确认；
        # 螺丝刀很细，夹住后开度也只有 5 左右，阈值取 2。
        amplitude = act_claw_amplitude()
        if amplitude < claw_grip_threshold:
            time.sleep(0.15)
            amplitude = act_claw_amplitude()
        print(f"  [抓取] 闭合完成，开度 {amplitude:.0f}")
        if amplitude < claw_grip_threshold:
            # 空抓：抬起来后回初始点重新抓，不去放置位
            print("  [抓取] 判断为空抓，抬回初始点重新抓")
            act_move(pose_at_safe_z(target))
            motion_id = act_movej(home_pose)
            motion_started = time.time()
            set_state("GO_HOME", "空抓，抬回初始点重新抓")
            return
        # 抬到了：抬起（movel）紧接着去放置位（movej），两段连着发，交融过渡
        act_move(pose_at_safe_z(target))
        motion_id = act_movej(place_pose)
        motion_started = time.time()
        set_state("PLACE_MOVE", f"抬起并去放置位 ({place_pose['x'] * 1000:.0f}, "
                                f"{place_pose['y'] * 1000:.0f}, {place_pose['z'] * 1000:.0f})")
        return

    # ---------- PLACE_MOVE：到放置位，张开夹爪 ----------
    if state == "PLACE_MOVE":
        if motion_id is None:
            return
        if act_motion_done(motion_id):
            motion_id = None
            act_claw_open()
            # 不等夹爪完全张开（要 1s），只等手指松开一点就立刻去下一个目标，
            # 剩下的张开过程跟运动重叠
            claw_deadline = time.time() + claw_release_s
            set_state("PLACE_OPEN", "张开夹爪放下物体")
        elif time.time() - motion_started > move_timeout_s:
            act_stop()
            motion_id = None
            reset("PLACE_MOVE 超时")
        return

    # ---------- PLACE_OPEN：松开后先回初始点，再从初始点去下一个目标 ----------
    if state == "PLACE_OPEN":
        if time.time() < claw_deadline:
            return
        cycle_count += 1
        finish_one_cycle()
        return


# todo 一次抓取结束后的去向：先回初始点（放置位直连桌面会撞急停），再从初始点去下一个
def finish_one_cycle():
    """完成一次抓取后先回初始点；到初始点后 IDLE 会重新识别并去下一个目标"""
    global motion_id, motion_started
    print(f"  [抓取] 完成第 {cycle_count} 次，先回初始点再去下一个")
    reset("回初始点")
    motion_id = act_movej(home_pose)
    motion_started = time.time()
    set_state("GO_HOME", "回初始点")
