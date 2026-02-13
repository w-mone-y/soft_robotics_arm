import time
import argparse
import numpy as np
import mujoco
import mujoco.viewer

N_CURVE = 25  # 必须和 XML 里 c0..c24 数量一致


def normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < eps:
        raise ValueError(f"Cannot normalize near-zero vector: {v}")
    return v / n


def mocap_id_by_body_name(model: mujoco.MjModel, body_name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    mid = model.body_mocapid[bid]
    if mid < 0:
        raise ValueError(f"Body '{body_name}' is not a mocap body.")
    return int(mid)


def actuator_id_by_name(model: mujoco.MjModel, actuator_name: str) -> int:
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
    if aid < 0:
        raise ValueError(f"Actuator '{actuator_name}' not found in XML.")
    return int(aid)


def enforce_min_spacing_in_t(ts, arc_length, min_sep_m):
    """
    对 t 序列做“最小间距投影”，保证：
      - 0 <= t1 <= t2 <= t3 <= 1
      - 相邻弧长间距 >= min_sep_m
    注意：我们不排序（保持 obj1->obj2->obj3 的身份顺序），只“推开”。
    """
    ts = np.array(ts, dtype=float)
    ts = np.clip(ts, 0.0, 1.0)

    if arc_length <= 0:
        raise ValueError("arc_length must be > 0")

    ds = float(min_sep_m) / float(arc_length)  # 米 -> t 间距
    ds = max(ds, 0.0)

    # 前向推开：保证单调且间距>=ds
    for i in range(1, len(ts)):
        ts[i] = max(ts[i], ts[i - 1] + ds)

    # 如果最后一个超过 1，则整体往回挪
    overflow = ts[-1] - 1.0
    if overflow > 0:
        ts -= overflow

    # 如果挪回去导致第一个 < 0，则把第一个钉到 0，再前向推一次
    if ts[0] < 0:
        ts[0] = 0.0
        for i in range(1, len(ts)):
            ts[i] = max(ts[i], ts[i - 1] + ds)

    # 最后夹紧一次
    ts = np.clip(ts, 0.0, 1.0)

    # 再保险：如果 ds 太大导致不可行（例如 3 个点需要的总长度 > 1），就尽力放置
    # 可行条件：0 + 2*ds <= 1
    if 2 * ds > 1.0:
        # 退化：均分到 [0,1]
        ts = np.array([0.0, 0.5, 1.0], dtype=float)

    return ts


def arc_point_fixed_start(
    t01: float,
    p0: np.ndarray,
    n: np.ndarray,
    t0: np.ndarray,
    arc_length: float,
    dtheta: float,
    eps_rad: float = 1e-4,
) -> np.ndarray:
    """
    弧长固定 + 起点固定 p0
    当 dtheta->0 时，自动退化为直线段（长度=arc_length）
    """
    t01 = float(np.clip(t01, 0.0, 1.0))

    n = normalize(n)
    # 把切线方向投影到平面内
    t0 = t0 - np.dot(t0, n) * n
    t0 = normalize(t0)

    dtheta = float(dtheta)

    # 接近 0：用直线段（避免 R = s/dtheta 除零）
    if abs(dtheta) < eps_rad:
        return p0 + (t01 * arc_length) * t0

    # 正常圆弧
    # u: 圆心->起点方向，满足 n × u = t0  (因此 u = t0 × n)
    u = normalize(np.cross(t0, n))
    R = arc_length / dtheta
    C = p0 - R * u

    theta = t01 * dtheta
    v = np.cross(n, u)  # 与 t0 同向

    return C + R * (np.cos(theta) * u + np.sin(theta) * v)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", type=str, default="three_objs_arc_control.xml")

    # 弧长固定（你现在就是 0.8）
    parser.add_argument("--arc_length", type=float, default=0.8)

    # 固定端点：圆弧起点
    parser.add_argument("--p0", type=float, nargs=3, default=[-0.3, 0.0, 0.35])

    # 平面选择（默认 xz）
    parser.add_argument("--plane", type=str, default="xz", choices=["xz", "xy", "yz"])

    # 可选：手动给法向/起点切线
    parser.add_argument("--normal", type=float, nargs=3, default=None)
    parser.add_argument("--tangent", type=float, nargs=3, default=None)

    # 三个点“期望”的位置（会被 min spacing 推开）
    parser.add_argument("--t1", type=float, default=0.2)
    parser.add_argument("--t2", type=float, default=0.5)
    parser.add_argument("--t3", type=float, default=0.8)

    # 控制滑条 actuator 名称
    parser.add_argument("--actuator", type=str, default="arc_angle_deg")

    # 角度上限（你 XML ctrlrange 是 0~60，所以默认也设 60；不一致也没关系，会 clip）
    parser.add_argument("--max_angle_deg", type=float, default=60.0)

    # 角度滤波：0=不过滤（响应最快），0.9=很平滑（更稳）
    parser.add_argument("--angle_smooth", type=float, default=0.85)

    # ===== 防重叠关键参数 =====
    # 你的 box 半尺寸是 0.04 => 边长 0.08
    parser.add_argument("--box_half", type=float, default=0.04, help="box half-size used for safe spacing")
    parser.add_argument("--extra_gap", type=float, default=0.015, help="extra safety gap (meters)")
    # 最小弧长间距 = 2*box_half + extra_gap；你也可以直接用 --min_sep 覆盖
    parser.add_argument("--min_sep", type=float, default=None, help="minimum center spacing along arc (meters)")

    parser.add_argument("--sleep", type=float, default=0.002)

    args = parser.parse_args()

    p0 = np.array(args.p0, dtype=float)

    # plane 默认法向 n 与切线 t0
    if args.plane == "xz":
        n_default = np.array([0.0, 1.0, 0.0])   # xz 平面法向是 y
        t0_default = np.array([0.0, 0.0, 1.0])  # 起点切线默认朝 +z
    elif args.plane == "xy":
        n_default = np.array([0.0, 0.0, 1.0])
        t0_default = np.array([1.0, 0.0, 0.0])
    else:  # yz
        n_default = np.array([1.0, 0.0, 0.0])
        t0_default = np.array([0.0, 0.0, 1.0])

    n = np.array(args.normal, dtype=float) if args.normal is not None else n_default
    t0 = np.array(args.tangent, dtype=float) if args.tangent is not None else t0_default

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)

    # mocap ids
    m1_id = mocap_id_by_body_name(model, "m1")
    m2_id = mocap_id_by_body_name(model, "m2")
    m3_id = mocap_id_by_body_name(model, "m3")
    curve_ids = [mocap_id_by_body_name(model, f"c{k}") for k in range(N_CURVE)]

    # actuator id（滑条）
    act_id = actuator_id_by_name(model, args.actuator)

    # 如果想自动读 XML 的 ctrlrange 上限，可以用这两行替代 max_angle_deg：
    # if model.actuator_ctrllimited[act_id]:
    #     args.max_angle_deg = float(model.actuator_ctrlrange[act_id][1])

    # 计算最小安全间距（弧长方向）
    if args.min_sep is None:
        # 至少一个边长 + 额外余量：0.08 + 0.015 = 0.095（默认）
        min_sep_m = 2.0 * float(args.box_half) + float(args.extra_gap)
    else:
        min_sep_m = float(args.min_sep)

    # 角度滤波初值
    angle_f = 0.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            # 读滑条角度（度）
            angle_now = float(data.ctrl[act_id])
            angle_now = float(np.clip(angle_now, 0.0, args.max_angle_deg))

            # 平滑一下，避免你拖动太快导致“硬推挤压”
            alpha = float(np.clip(args.angle_smooth, 0.0, 0.99))
            angle_f = alpha * angle_f + (1.0 - alpha) * angle_now

            dtheta = np.deg2rad(angle_f)

            # ====== 防交错核心：对 t 做最小间距投影 ======
            ts = enforce_min_spacing_in_t(
                [args.t1, args.t2, args.t3],
                arc_length=args.arc_length,
                min_sep_m=min_sep_m,
            )
            t1, t2, t3 = ts.tolist()

            # 三个目标点（起点固定的弧上）
            p1 = arc_point_fixed_start(t1, p0, n, t0, args.arc_length, dtheta)
            p2 = arc_point_fixed_start(t2, p0, n, t0, args.arc_length, dtheta)
            p3 = arc_point_fixed_start(t3, p0, n, t0, args.arc_length, dtheta)

            data.mocap_pos[m1_id] = p1
            data.mocap_pos[m2_id] = p2
            data.mocap_pos[m3_id] = p3

            # 曲线可视化采样点（c0..c24）
            for k in range(N_CURVE):
                tt = k / (N_CURVE - 1)
                pk = arc_point_fixed_start(tt, p0, n, t0, args.arc_length, dtheta)
                data.mocap_pos[curve_ids[k]] = pk

            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(args.sleep)


if __name__ == "__main__":
    main()