import csv
import os
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d


class ReferencePoint:
    def __init__(self, x: float, y: float, s: float = 0.0,
                 heading: float = 0.0, curvature: float = 0.0,
                 index: int = -1, ref_speed: float = 0.0):
        self.x = x
        self.y = y
        self.position = np.array([x, y])
        self.index = index
        self.s = s
        self.curvature = curvature
        self.heading = heading
        self.ref_speed = ref_speed

    def __str__(self):
        """自定义字符串输出，方便查看点信息"""
        return (f"ReferencePoint(index={self.index}, x={self.x:.3f}, y={self.y:.3f}, "
                f"s={self.s:.3f}, heading={self.heading:.3f}rad)")

    def __repr__(self):
        """控制台打印列表时的格式化输出"""
        return self.__str__()

    def calculate_distance(self, other_point: 'ReferencePoint') -> float:
        """
        计算与另一个参考点的欧氏距离

        Args:
            other_point (ReferencePoint): 另一个参考点

        Returns:
            float: 两点之间的距离
        """
        dx = self.x - other_point.x
        dy = self.y - other_point.y
        return np.sqrt(dx ** 2 + dy ** 2)


class ReferenceLine:
    def __init__(self, file_path: str = None, ref_speed: float = 30, name: str = ""):
        self.points = []  # 存储所有参考点的列表，元素为ReferencePoint对象
        self.total_length = 0.0  # 参考线总长度
        self.num_points = 0  # 参考点总数
        self.is_closed = False  # 是否为闭合赛道（起点终点重合）
        self.closure_tolerance = 3.0  # 判断点重合的容差（单位与坐标一致）
        self.current_idx = 0
        self.ref_speed = ref_speed  # 参考速度, TODO: 后续可以拓展至speed profile
        self.name = name  # 参考线名称

        if file_path and os.path.exists(file_path):
            self.load_from_carsimcsv(file_path)
            self.check_if_closed()  # 新增：检查是否为闭合赛道
            self.calculate_arc_length()
            self.calculate_tangent_angle()
            self.calculate_curvature()

    def load_from_carsimcsv(self, path: str) -> None:
        """
        从CarSim CSV文件加载数据，创建并填充ReferencePoint对象列表

        Args:
            path (str): CSV文件路径
        """
        # 先清空现有数据，避免重复加载
        self.points.clear()
        self.num_points = 0
        self.current_idx = 0

        # 检查文件是否存在
        if not os.path.exists(path):
            raise FileNotFoundError(f"CSV文件不存在：{path}")

        # 从文件路径提取文件名（不含扩展名）作为参考线名称
        if not self.name:
            self.name = os.path.splitext(os.path.basename(path))[0]

        # 读取CSV文件并创建参考点
        x_coords, y_coords = [], []
        with open(path, 'r') as file:
            reader = csv.reader(file)
            next(reader)  # 跳过表头行
            for row in reader:
                try:
                    x = float(row[0])
                    y = float(row[1])
                    x_coords.append(x)
                    y_coords.append(y)
                except (IndexError, ValueError) as e:
                    print(f"警告：跳过无效数据行 {row}，错误信息：{e}")
                    continue

        # 创建ReferencePoint对象并赋值索引
        for idx, (x, y) in enumerate(zip(x_coords, y_coords)):
            point = ReferencePoint(x, y)
            point.index = idx  # 设置点在参考线中的索引
            point.ref_speed = self.ref_speed
            self.points.append(point)

        self.num_points = len(self.points)
        # print(f"成功从 {path} 加载参考线，共 {self.num_points} 个参考点")

    def check_if_closed(self) -> bool:
        """
        检查参考线是否为闭合赛道（起点和终点是否重合）

        Returns:
            bool: 若起点终点重合则返回True，否则返回False
        """
        if self.num_points < 2:
            self.is_closed = False
            return self.is_closed

        start_point = self.points[0]
        end_point = self.points[-1]
        distance = start_point.calculate_distance(end_point)

        self.is_closed = distance < self.closure_tolerance
        # print(f"赛道{'是' if self.is_closed else '不是'}闭合的，起点终点距离: {distance:.6f}")
        return self.is_closed

    def calculate_tangent_angle(self, smooth_sigma: float = 2.0) -> None:
        """
        计算每个参考点的航向角，并对航向角序列进行高斯平滑,
        消除因坐标点微小噪声引起的航向角抖动.

        Args:
            smooth_sigma (float): 高斯平滑标准差，越大越平滑
        """
        if self.num_points < 2:
            print("警告: 参考点数量不足，无法计算航向角")
            return

        # 计算中间点的航向角
        for i in range(1, self.num_points - 1):
            prev_point = self.points[i - 1]
            next_point = self.points[i + 1]
            dx = next_point.x - prev_point.x
            dy = next_point.y - prev_point.y
            self.points[i].heading = np.arctan2(dy, dx)

        # 处理起点
        dx = self.points[1].x - self.points[0].x
        dy = self.points[1].y - self.points[0].y
        self.points[0].heading = np.arctan2(dy, dx)

        # 处理终点
        dx = self.points[-1].x - self.points[-2].x
        dy = self.points[-1].y - self.points[-2].y
        self.points[-1].heading = np.arctan2(dy, dx)

        # 对航向角序列进行高斯平滑（通过复数旋转处理[-π,π]环绕问题）
        if smooth_sigma > 0 and self.num_points > 4:
            headings = np.array([p.heading for p in self.points])
            # 转为复数单位向量，平滑后再还原角度，避免±π跳变造成平滑失真
            cos_h = np.cos(headings)
            sin_h = np.sin(headings)

            if self.is_closed:
                pad_len = min(int(smooth_sigma * 4), self.num_points // 2)
                cos_padded = np.concatenate([cos_h[-pad_len:], cos_h, cos_h[:pad_len]])
                sin_padded = np.concatenate([sin_h[-pad_len:], sin_h, sin_h[:pad_len]])
                cos_smooth = gaussian_filter1d(cos_padded, sigma=smooth_sigma)[pad_len: pad_len + self.num_points]
                sin_smooth = gaussian_filter1d(sin_padded, sigma=smooth_sigma)[pad_len: pad_len + self.num_points]
            else:
                cos_smooth = gaussian_filter1d(cos_h, sigma=smooth_sigma)
                sin_smooth = gaussian_filter1d(sin_h, sigma=smooth_sigma)

            smooth_headings = np.arctan2(sin_smooth, cos_smooth)
            for i, point in enumerate(self.points):
                point.heading = float(smooth_headings[i])

    def calculate_arc_length(self) -> None:
        """计算每个参考点沿参考线的弧长"""
        if self.num_points < 2:
            print("警告: 参考点数量不足，无法计算弧长")
            return

        # 第一个点的弧长为0
        self.points[0].s = 0.0
        total_length = 0.0

        # 从第二个点开始计算累计弧长
        for i in range(1, self.num_points):
            prev_point = self.points[i - 1]
            curr_point = self.points[i]

            # 计算两点之间的距离
            distance = prev_point.calculate_distance(curr_point)
            total_length += distance

            # 赋值当前点的弧长
            curr_point.s = total_length

        self.total_length = total_length
        # print(f"参考线总长度: {self.total_length:.3f} 单位")

    def calculate_curvature(self, window_size: int = 21, smooth_sigma: float = 5.0) -> None:
        """
        计算每个参考点处的曲率。
        使用均匀索引参数化（而非弧长参数化）的滑动窗口多项式拟合,
        避免非均匀采样导致的拟合病态问题，再进行高斯平滑后处理。

        κ = (x'·y'' - y'·x'') / (x'^2 + y'^2)^(3/2)

        Args:
            window_size (int): 滑动窗口大小（建议奇数，≥11）
            smooth_sigma (float): 高斯平滑标准差
        """
        if self.num_points < 4:
            print("警告: 参考点数量不足，无法计算曲率（需要至少4个点）")
            return

        window_size = min(window_size | 1, self.num_points if self.num_points % 2 == 1 else self.num_points - 1)
        half_window = window_size // 2
        raw_curvatures = np.zeros(self.num_points)

        x_arr = np.array([p.x for p in self.points])
        y_arr = np.array([p.y for p in self.points])

        for i in range(self.num_points):
            # 构建窗口索引（均匀整数索引，天然等间隔，避免非均匀弧长导致病态）
            if self.is_closed:
                indices = [(i - half_window + k) % self.num_points for k in range(window_size)]
            else:
                start_idx = max(0, i - half_window)
                end_idx = min(self.num_points, start_idx + window_size)
                start_idx = max(0, end_idx - window_size)
                indices = list(range(start_idx, end_idx))

            wx = x_arr[indices]
            wy = y_arr[indices]

            # 使用均匀整数参数 t（以当前点为0，范围约[-half_window, half_window]）
            # 均匀参数化使拟合矩阵条件数最优，彻底避免非均匀弧长导致的病态
            n = len(indices)
            # 找到当前点 i 在窗口内的局部位置
            if self.is_closed:
                local_pos = half_window  # 循环窗口中当前点始终在中间
            else:
                local_pos = i - indices[0]

            t = np.arange(n, dtype=float) - local_pos  # 以当前点为原点的均匀参数

            try:
                # 三次多项式拟合：x(t), y(t)
                # 使用 np.polynomial.polynomial.polyfit（比 np.polyfit 数值更稳定）
                # 系数顺序：[c0, c1, c2, c3] 对应 c0 + c1*t + c2*t^2 + c3*t^3
                cx = np.polynomial.polynomial.polyfit(t, wx, deg=3)
                cy = np.polynomial.polynomial.polyfit(t, wy, deg=3)

                # 在 t=0（当前点）处的一阶和二阶导数
                # x(t) = cx[0] + cx[1]*t + cx[2]*t^2 + cx[3]*t^3
                # x'(t) = cx[1] + 2*cx[2]*t + 3*cx[3]*t^2  → t=0: cx[1]
                # x''(t) = 2*cx[2] + 6*cx[3]*t             → t=0: 2*cx[2]
                dx1 = cx[1]
                dy1 = cy[1]
                dx2 = 2.0 * cx[2]
                dy2 = 2.0 * cy[2]

                denom = (dx1 ** 2 + dy1 ** 2) ** 1.5
                if denom < 1e-10:
                    raw_curvatures[i] = 0.0
                else:
                    raw_curvatures[i] = (dx1 * dy2 - dy1 * dx2) / denom
            except (np.linalg.LinAlgError, ValueError):
                raw_curvatures[i] = 0.0

        # 高斯平滑后处理
        if smooth_sigma > 0:
            if self.is_closed:
                pad_len = min(int(smooth_sigma * 4), self.num_points // 2)
                padded = np.concatenate([raw_curvatures[-pad_len:],
                                         raw_curvatures,
                                         raw_curvatures[:pad_len]])
                smoothed = gaussian_filter1d(padded, sigma=smooth_sigma)
                raw_curvatures = smoothed[pad_len: pad_len + self.num_points]
            else:
                raw_curvatures = gaussian_filter1d(raw_curvatures, sigma=smooth_sigma)

        for i, point in enumerate(self.points):
            point.curvature = float(raw_curvatures[i])

    def get_coords_dict(self) -> dict:
        """
        获取参考线的x、y坐标字典（兼容原有代码格式）

        Returns:
            dict: 包含'x'和'y'键，对应坐标列表
        """
        x_coords = [point.x for point in self.points]
        y_coords = [point.y for point in self.points]
        return {'x': x_coords, 'y': y_coords}

    def find_nearest_point(self, x: float, y: float) -> tuple[ReferencePoint, float]:
        """
        找到参考线上与给定坐标(x, y)最近的点
        优化：当is_closed=True时，仅在current_idx附近窗口查找（高效），否则全局查找
        注意：每次查找后会更新self.current_idx，保证窗口跟随车辆位置移动。

        Args:
            x (float): 目标点x坐标
            y (float): 目标点y坐标

        Returns:
            tuple[ReferencePoint, float]: 最近的参考点及其距离
        """
        if not self.points:
            raise ValueError("参考线没有任何点数据")

        min_distance = float('inf')
        nearest_point = None

        # 核心逻辑：is_closed=True时，仅查找current_idx前后共50个点（循环索引）
        if self.is_closed:
            total_candidate_points = 50
            start_idx = self.current_idx if 0 <= self.current_idx < self.num_points else 0
            candidate_indices = []

            # 计算向前（索引增大）和向后（索引减小）的偏移，共50个点
            for offset in range(-(total_candidate_points // 2), (total_candidate_points + 1) // 2):
                # 取模运算实现闭合参考线的索引循环
                current_idx = (start_idx + offset) % self.num_points
                candidate_indices.append(current_idx)

            # 去重（避免点数量小于50时出现重复索引）
            candidate_indices = list(set(candidate_indices))
            # 确保索引有效
            candidate_indices = [idx for idx in candidate_indices if 0 <= idx < self.num_points]

            # 仅遍历50个候选点计算距离
            for idx in candidate_indices:
                point = self.points[idx]
                target_point = ReferencePoint(x, y)
                distance = point.calculate_distance(target_point)

                if distance < min_distance:
                    min_distance = distance
                    nearest_point = point

            # 容错：当局部窗口未命中（例如reset后位置跳变），退化为全局搜索
            # 阈值使用窗口点最大可能弦长的经验量级，避免误触发
            if nearest_point is None or min_distance > self.closure_tolerance * 20:
                min_distance = float('inf')
                nearest_point = None
                for point in self.points:
                    dx = point.x - x
                    dy = point.y - y
                    distance = np.sqrt(dx ** 2 + dy ** 2)
                    if distance < min_distance:
                        min_distance = distance
                        nearest_point = point
        else:
            # is_closed=False时，执行原有全局遍历逻辑
            for point in self.points:
                dx = point.x - x
                dy = point.y - y
                distance = np.sqrt(dx ** 2 + dy ** 2)

                if distance < min_distance:
                    min_distance = distance
                    nearest_point = point

        # 关键修复：实时更新索引，保证下一步局部窗口围绕当前位置
        if nearest_point is not None and nearest_point.index is not None and nearest_point.index >= 0:
            self.current_idx = nearest_point.index

        return nearest_point, min_distance

    def calculate_projection_by_curvature(self, x: float, y: float, match_point: ReferencePoint) -> ReferencePoint:
        """
        基于弧度和曲率计算自车位置到参考线的投影点。以匹配点为中心，利用其曲率构建局部拟合圆，
        计算自车位置到该圆（参考线局部曲线）的投影点，再通过弧长插值补充投影点的完整几何信息。
        Args:
            x: 自车x坐标
            y: 自车y坐标
            match_point: 参考线匹配点（最近离散点）
        Returns:
            ReferencePoint: 精确投影点（包含x、y、s、heading、curvature）
        """
        match_idx = match_point.index
        if not (0 <= match_idx < self.num_points):
            raise ValueError(f"匹配点索引{match_idx}无效，超出参考线点索引范围[0, {self.num_points - 1}]")

        # 2. 获取匹配点的核心几何参数
        m_x, m_y = match_point.x, match_point.y  # 匹配点坐标
        m_theta = match_point.heading  # 匹配点朝向（弧度）
        m_k = match_point.curvature  # 匹配点曲率
        m_s = match_point.s  # 匹配点弧长

        # 3. 构造自车相对于匹配点的局部坐标系
        # 局部坐标系：原点=匹配点，x轴=匹配点朝向，y轴=垂直朝向（左为正）
        dx_global = x - m_x
        dy_global = y - m_y
        # 坐标变换矩阵（全局转局部）
        u = dx_global * np.cos(m_theta) + dy_global * np.sin(m_theta)  # 局部x轴（沿参考线朝向）
        v = -dx_global * np.sin(m_theta) + dy_global * np.cos(m_theta)  # 局部y轴（垂直参考线朝向，左正）

        # 4. 分情况计算投影点（基于曲率，非线段近似）
        proj_u, proj_v = 0.0, 0.0
        if abs(m_k) < 1e-6:
            # 情况1：曲率接近0（参考线局部为直线）
            proj_u = u
            proj_v = 0.0
        else:
            # 情况2：曲率非0（参考线局部为圆弧，曲率半径 R=1/|m_k|）
            R = 1.0 / abs(m_k)  # 曲率半径
            # 圆弧圆心在局部坐标系下的位置（由曲率符号决定）
            center_u_local = 0.0
            center_v_local = R if m_k > 0 else -R

            # 自车在局部坐标系下到圆弧圆心的向量
            vec_self_to_center_u = u - center_u_local
            vec_self_to_center_v = v - center_v_local
            # 自车到圆心的距离
            dist_self_to_center = np.sqrt(vec_self_to_center_u ** 2 + vec_self_to_center_v ** 2)

            # 投影点：自车与圆心的连线与圆弧的交点（圆弧上最近点）
            proj_vec_u = center_u_local + (vec_self_to_center_u / dist_self_to_center) * R
            proj_vec_v = center_v_local + (vec_self_to_center_v / dist_self_to_center) * R
            proj_u, proj_v = proj_vec_u, proj_vec_v

        # 5. 投影点从局部坐标系转换回全局坐标系
        proj_x_global = m_x + proj_u * np.cos(m_theta) - proj_v * np.sin(m_theta)
        proj_y_global = m_y + proj_u * np.sin(m_theta) + proj_v * np.cos(m_theta)

        # 6. 计算投影点的弧长s、朝向heading、曲率curvature（插值补充，兼容闭合参考线）
        # 直接用match_idx获取前后相邻点（无需额外计算）
        prev_idx = (match_idx - 1) % self.num_points if self.is_closed else match_idx - 1
        next_idx = (match_idx + 1) % self.num_points if self.is_closed else match_idx + 1
        prev_point = self.points[prev_idx] if prev_idx >= 0 else match_point
        next_point = self.points[next_idx] if next_idx < self.num_points else match_point

        # 弧长插值：基于局部纵向偏移proj_u估算投影点弧长
        s_prev = prev_point.s
        s_next = next_point.s
        s_delta = s_next - s_prev if s_next > s_prev else (
                s_next + self.points[-1].s - s_prev) if self.is_closed else 0.0
        proj_s = m_s + proj_u

        # 朝向角插值：处理角度跨0问题，基于弧长比例插值
        theta_prev = prev_point.heading
        theta_next = next_point.heading
        theta_delta = np.arctan2(np.sin(theta_next - theta_prev), np.cos(theta_next - theta_prev))
        if s_delta < 1e-8:
            proj_theta = m_theta
            proj_k = m_k
            proj_ref_speed = match_point.ref_speed
        else:
            s_ratio = (proj_s - s_prev) / s_delta
            s_ratio = max(0.0, min(1.0, s_ratio))  # 限制比例范围
            proj_theta = theta_prev + s_ratio * theta_delta
            k_prev = prev_point.curvature
            k_next = next_point.curvature
            proj_k = k_prev + s_ratio * (k_next - k_prev)
            speed_prev = prev_point.ref_speed
            speed_next = next_point.ref_speed
            proj_ref_speed = speed_prev + s_ratio * (speed_next - speed_prev)

        # 7. 构造投影点并返回（可给投影点也添加index，按需选择）
        projection_point = ReferencePoint(
            x=proj_x_global,
            y=proj_y_global,
            s=proj_s,
            heading=proj_theta,
            curvature=proj_k,
            index=match_idx,  # 投影点可继承匹配点索引，或按需计算
            ref_speed=proj_ref_speed
        )

        return projection_point

    def calculate_projection_point(self, x: float, y: float, match_point: ReferencePoint) -> ReferencePoint:
        """
        根据匹配点（已知index），计算自车位置到参考线的精确投影点
        Args:
            x: 自车x坐标
            y: 自车y坐标
            match_point: 已找到的参考线最近离散点（自带有效index属性）
        Returns:
            ReferencePoint: 自车在参考线上的投影点（包含x、y、s、heading信息）
        """
        if self.num_points < 2:
            # 参考线只有1个点时，投影点就是该点本身
            return match_point

        # 核心优化：直接获取匹配点索引，无需遍历参考线
        match_idx = match_point.index
        # 校验索引有效性，避免数组越界
        if not (0 <= match_idx < self.num_points):
            raise ValueError(f"匹配点索引{match_idx}无效，超出参考线点索引范围[0, {self.num_points - 1}]")

        # 2. 确定匹配点相邻的两个点，组成候选线段（兼容闭合参考线）
        # 候选线段1：match_idx 和 match_idx+1
        # 候选线段2：match_idx-1 和 match_idx（避免匹配点在段端点时漏检）
        candidate_segments = []
        num_points = self.num_points

        # 处理线段 [match_idx, next_idx]
        next_idx = (match_idx + 1) % num_points if self.is_closed else match_idx + 1
        if next_idx < num_points or self.is_closed:
            candidate_segments.append((match_idx, next_idx))

        # 处理线段 [prev_idx, match_idx]
        prev_idx = (match_idx - 1) % num_points if self.is_closed else match_idx - 1
        if prev_idx >= 0 or self.is_closed:
            candidate_segments.append((prev_idx, match_idx))

        # 3. 计算自车到每个候选线段的投影，找到最近的投影点
        query_point = np.array([x, y])
        min_proj_dist = float('inf')
        best_proj_point = None

        for seg_p1_idx, seg_p2_idx in candidate_segments:
            p1 = self.points[seg_p1_idx]
            p2 = self.points[seg_p2_idx]

            # 转为向量格式
            p1_vec = np.array([p1.x, p1.y])
            p2_vec = np.array([p2.x, p2.y])
            seg_vec = p2_vec - p1_vec
            seg_len_sq = np.dot(seg_vec, seg_vec)  # 线段长度的平方（避免开方，提升效率）

            if seg_len_sq < 1e-8:
                # 线段长度接近0，投影点即为p1
                proj_vec = p1_vec
                proj_dist = np.linalg.norm(query_point - proj_vec)
            else:
                # 向量投影计算：t为投影参数（t∈[0,1]表示投影在段内）
                t = np.dot(query_point - p1_vec, seg_vec) / seg_len_sq
                # 限制t在[0,1]区间内（超出线段范围则取端点）
                t_clamped = max(0.0, min(1.0, t))
                # 计算投影点坐标
                proj_vec = p1_vec + t_clamped * seg_vec
                # 计算自车到投影点的距离
                proj_dist = np.linalg.norm(query_point - proj_vec)

            # 更新最优投影点
            if proj_dist < min_proj_dist:
                min_proj_dist = proj_dist
                # 构造投影点（补充弧长s和朝向heading信息）
                proj_x, proj_y = proj_vec[0], proj_vec[1]
                proj_point = ReferencePoint(proj_x, proj_y)
                # 计算投影点的弧长s（基于线段弧长插值）
                seg_len = np.sqrt(seg_len_sq)
                proj_point.s = p1.s + t_clamped * seg_len
                # 计算投影点的朝向heading（基于线段端点朝向插值）
                proj_point.heading = p1.heading + t_clamped * (p2.heading - p1.heading)
                proj_point.ref_speed = p1.ref_speed + t_clamped * (p2.ref_speed - p1.ref_speed)
                best_proj_point = proj_point

        return best_proj_point if best_proj_point is not None else match_point

    def find_nearest_point_by_s(self, target_s: float) -> ReferencePoint:
        """
        根据给定的弧长s，查找参考线上最接近的匹配点

        Args:
            target_s (float): 目标弧长值

        Returns:
            ReferencePoint: 最接近目标弧长的参考点

        Raises:
            ValueError: 当参考线没有点数据时抛出
        """
        if not self.points:
            raise ValueError("参考线没有任何点数据，无法查找匹配点")

        # 处理闭合赛道的s值（超出总长度时取模）
        if self.is_closed:
            target_s = target_s % self.total_length

        # 处理s值超出范围的情况（非闭合赛道）
        if target_s <= 0.0:
            return self.points[0]
        if target_s >= self.total_length:
            return self.points[-1]

        # 使用二分查找快速定位s值所在区间
        left, right = 0, self.num_points - 1
        while left < right:
            mid = (left + right) // 2
            if self.points[mid].s < target_s:
                left = mid + 1
            else:
                right = mid

        # 比较左右两个点哪个更接近目标s
        if left == 0:
            return self.points[0]
        if left == self.num_points:
            return self.points[-1]

        prev_point = self.points[left - 1]
        curr_point = self.points[left]

        if (target_s - prev_point.s) <= (curr_point.s - target_s):
            return prev_point
        else:
            return curr_point

    def plot(self, save_path: str = None, show: bool = True, plot_heading: bool = False) -> None:
        """
        绘制参考线（可选保存或显示图像，可选择显示航向角）

        Args:
            save_path (str, optional): 图像保存路径，默认不保存
            show (bool, optional): 是否显示图像，默认显示
            plot_heading (bool, optional): 是否显示航向角箭头，默认不显示
        """
        if self.num_points == 0:
            print("警告：参考线无数据，无法绘制")
            return

        coords_dict = self.get_coords_dict()
        x = coords_dict['x']
        y = coords_dict['y']

        plt.figure(figsize=(8, 6))
        plt.plot(x, y, 'b-', linewidth=1.5, label='Reference Line')
        plt.scatter(x[0], y[0], c='red', s=80, label='Start Point', zorder=5)
        plt.scatter(x[-1], y[-1], c='orange', s=80, label='End Point', zorder=5)

        # 绘制航向角箭头（每隔一定间隔绘制，避免过于密集）
        if plot_heading and self.num_points > 1:
            step = max(1, self.num_points // 20)  # 最多显示20个箭头
            for i in range(0, self.num_points, step):
                point = self.points[i]
                # 箭头长度为参考线平均步长的1/2
                avg_step = self.total_length / self.num_points if self.num_points > 0 else 1.0
                arrow_len = avg_step / 2
                # 计算箭头终点
                end_x = point.x + arrow_len * np.cos(point.heading)
                end_y = point.y + arrow_len * np.sin(point.heading)
                plt.arrow(point.x, point.y, end_x - point.x, end_y - point.y,
                          color='green', width=0.01, head_width=0.1, length_includes_head=True)

        plt.xlabel('X Coordinate')
        plt.ylabel('Y Coordinate')
        plt.title('Reference Line Visualization')
        plt.legend()
        plt.axis('equal')  # 等比例显示，避免航向角视觉失真
        plt.grid(alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"参考线图像已保存至：{save_path}")
        if show:
            plt.show()
        plt.close()

    def plot_curvature(self, save_path: str = None, show: bool = True) -> None:
        """绘制曲率分布图"""
        if self.num_points < 2:
            print("警告：参考点数量不足，无法绘制曲率图")
            return

        s = [p.s for p in self.points]
        curvature = [p.curvature for p in self.points]
        # print(max(curvature), min(curvature), np.mean(curvature), np.median(curvature))
        plt.figure(figsize=(10, 4))
        plt.plot(s, curvature, 'r-', linewidth=1.5)
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        plt.xlabel('Arc Length (s)')
        plt.ylabel('Curvature')
        plt.title('Curvature Profile Along Reference Line')
        plt.grid(alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"曲率图像已保存至：{save_path}")
        if show:
            plt.show()
        plt.close()

    def plot_heading(self, save_path: str = None, show: bool = True) -> None:
        """绘制航向角分布图"""
        if self.num_points < 2:
            print("警告：参考点数量不足，无法绘制航向角图")
            return

        s = [p.s for p in self.points]
        heading = [p.heading for p in self.points]

        plt.figure(figsize=(10, 4))
        plt.plot(s, heading, 'g-', linewidth=1.5)
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        plt.xlabel('Arc Length (s)')
        plt.ylabel('Heading Angle (rad)')
        plt.title('Heading Profile Along Reference Line')
        plt.grid(alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"航向角图像已保存至：{save_path}")
        if show:
            plt.show()
        plt.close()

    def plot_reference_speed(self, d, mu, g=9.81, save_path: str = None, show: bool = True) -> None:
        """绘制参考速度分布图"""
        if self.num_points < 2:
            print("警告：参考点数量不足，无法绘制参考速度图")
            return

        s = [p.s for p in self.points]
        curvature = [p.curvature for p in self.points]
        max_curvature = max(abs(k) for k in curvature)
        # 分位数前15%的曲率
        q15_curvature = np.percentile([abs(k) for k in curvature], 85)
        max_speed = min(10.0, np.sqrt(d * mu * g / (max_curvature + 1e-6))) if max_curvature > 1e-6 else 100.0
        q15_speed = min(10.0, np.sqrt(d * mu * g / (q15_curvature + 1e-6))) if q15_curvature > 1e-6 else 100.0
        print(f"max_speed: {max_speed:.2f} m/s, q15_speed: {q15_speed:.2f} m/s, max_curvature: {max_curvature:.4f}, q15_curvature: {q15_curvature:.4f}")
        ref_speed = [p.ref_speed for p in self.points]  # 使用计算得到的参考速度
        plt.figure(figsize=(10, 4))
        plt.plot(s, ref_speed, 'm-', linewidth=1.5)
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        plt.xlabel('Arc Length (s)')
        plt.ylabel('Reference Speed')
        plt.title('Reference Speed Profile Along Reference Line')
        plt.grid(alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"参考速度图像已保存至：{save_path}")
        if show:
            plt.show()
        plt.close()

    def calculate_speed_profile(
            self,
            d_max: float,
            mu_road: float,
            g: float = 9.81,
            min_speed_kmh: float = 0.0,
            max_speed_kmh: float = 50.0,
            a_x_max_accel: float = 2.0,   # 新增：最大纵向加速度 (m/s^2)
            a_x_max_brake: float = 3.0,   # 新增：最大纵向减速度 (m/s^2)
            use_friction_circle: bool = True,  # 新增：是否使用摩擦力圆耦合动态分配加减速
            curvature_eps: float = 1e-6,
        ) -> None:
            """
            基于曲率、侧向极限以及纵向运动学（前向加速/后向刹车）构建参考速度Profile。
            """
            if self.num_points < 2:
                return

            # 1. 基础参数与单位转换
            d_max = max(0.0, float(d_max))
            mu_road = max(0.0, float(mu_road))
            g = max(0.0, float(g))
            
            max_speed_ms = float(max_speed_kmh) / 3.6
            min_speed_ms = float(min_speed_kmh) / 3.6
            
            # 车辆能产生的最大绝对合加速度
            a_max_total = d_max * mu_road * g  

            # 2. 计算点之间的物理距离差 (ds)
            ds = np.zeros(self.num_points)
            for i in range(1, self.num_points):
                ds[i] = self.points[i].s - self.points[i-1].s
                
            if self.is_closed:
                # 如果是闭合赛道，起点的ds是终点到起点的距离
                ds[0] = self.points[0].calculate_distance(self.points[-1])
            else:
                ds[0] = ds[1] if self.num_points > 1 else 0.0

            # 3. 计算基于纯曲率的原始速度限制 (Raw Limit)
            v_raw_ms = np.zeros(self.num_points)
            for i, p in enumerate(self.points):
                kappa = abs(p.curvature)
                if kappa < curvature_eps:
                    v_raw_ms[i] = max_speed_ms
                else:
                    v = np.sqrt(a_max_total / kappa)
                    v_raw_ms[i] = min(v, max_speed_ms)

            # 初始安全速度设为曲率限制速度
            v_safe_ms = v_raw_ms.copy()
            
            # 针对闭合赛道，我们需要遍历两遍以确保缝合处的限制能传播一整圈
            passes = 2 if self.is_closed else 1

            # 4. 后向扫描 (Backward Pass) —— 保证能安全刹车降速入弯
            # 公式: v_{i-1} <= sqrt(v_i^2 + 2 * a_brake * ds_i)
            for _ in range(passes):
                for i in range(self.num_points - 1, 0, -1):
                    if use_friction_circle:
                        # 计算当前点因转向消耗的侧向加速度
                        a_y = (v_safe_ms[i] ** 2) * abs(self.points[i].curvature)
                        # 剩余可用的纵向刹车加速度（摩擦力圆分配）
                        a_brake_avail = np.sqrt(max(0.0, a_max_total**2 - a_y**2))
                        a_brake = min(a_x_max_brake, a_brake_avail)
                    else:
                        a_brake = a_x_max_brake

                    v_safe_ms[i-1] = min(v_safe_ms[i-1], np.sqrt(v_safe_ms[i]**2 + 2 * a_brake * ds[i]))

                # 闭合赛道特殊处理：从第0个点刹车到第-1个点（终点）
                if self.is_closed:
                    if use_friction_circle:
                        a_y = (v_safe_ms[0] ** 2) * abs(self.points[0].curvature)
                        a_brake_avail = np.sqrt(max(0.0, a_max_total**2 - a_y**2))
                        a_brake = min(a_x_max_brake, a_brake_avail)
                    else:
                        a_brake = a_x_max_brake
                    v_safe_ms[-1] = min(v_safe_ms[-1], np.sqrt(v_safe_ms[0]**2 + 2 * a_brake * ds[0]))

            # 5. 前向扫描 (Forward Pass) —— 保证出弯加速符合车辆动力限制
            # 公式: v_i <= sqrt(v_{i-1}^2 + 2 * a_accel * ds_i)
            for _ in range(passes):
                start_idx = 0 if self.is_closed else 1
                
                if self.is_closed:
                    # 闭合赛道特殊处理：从终点加速到第0个点
                    if use_friction_circle:
                        a_y = (v_safe_ms[-1] ** 2) * abs(self.points[-1].curvature)
                        a_accel_avail = np.sqrt(max(0.0, a_max_total**2 - a_y**2))
                        a_accel = min(a_x_max_accel, a_accel_avail)
                    else:
                        a_accel = a_x_max_accel
                    v_safe_ms[0] = min(v_safe_ms[0], np.sqrt(v_safe_ms[-1]**2 + 2 * a_accel * ds[0]))
                    start_idx = 1 # 继续正常遍历

                for i in range(start_idx, self.num_points):
                    if use_friction_circle:
                        a_y = (v_safe_ms[i-1] ** 2) * abs(self.points[i-1].curvature)
                        a_accel_avail = np.sqrt(max(0.0, a_max_total**2 - a_y**2))
                        a_accel = min(a_x_max_accel, a_accel_avail)
                    else:
                        a_accel = a_x_max_accel

                    v_safe_ms[i] = min(v_safe_ms[i], np.sqrt(v_safe_ms[i-1]**2 + 2 * a_accel * ds[i]))

            # 6. 单位转回 km/h 并赋值给节点
            v_final_kmh = np.clip(v_safe_ms * 3.6, min_speed_kmh, max_speed_kmh)

            for i, point in enumerate(self.points):
                point.ref_speed = float(v_final_kmh[i])


if __name__ == "__main__":
    PARAMS_FILE = r"pycarsimlib\configs\scenario_datas\race_track.csv"
    reference_line = ReferenceLine()
    try:
        # 从CSV加载参考点数据
        reference_line.load_from_carsimcsv(PARAMS_FILE)
        reference_line.check_if_closed()  # 检查是否为闭合赛道
        # 计算弧长、航向角和曲率
        reference_line.calculate_arc_length()
        reference_line.calculate_tangent_angle()
        reference_line.calculate_curvature()

        # 查看前5个参考点信息
        print("\n前5个参考点信息：")
        for point_ in reference_line.points[:5]:
            print(point_)

        # 绘制参考线（包含航向角箭头）
        reference_line.plot(plot_heading=True)

        # 绘制曲率和航向角分布图
        reference_line.plot_curvature()
        reference_line.plot_heading()
        reference_line.calculate_speed_profile(d_max=0.5, mu_road=0.1)
        reference_line.plot_reference_speed(d=0.5, mu=0.1)
        print(reference_line.total_length)

    except Exception as error:
        print(f"错误：{error}")
