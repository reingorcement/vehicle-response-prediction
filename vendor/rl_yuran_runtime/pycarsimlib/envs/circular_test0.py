import random
import numpy as np
from datetime import timedelta
from typing import Dict, List
from pycarsimlib.core import CarsimManager
from pycarsimlib.configs.vehicle_parameters import VehicleParams
from pycarsimlib.referenceLine.reference_line import ReferenceLine, ReferencePoint
from pycarsimlib.utils.unit_trans import *
from pycarsimlib.utils.math import *
from pycarsimlib.models.tire_model.magic_formula import PacejkaModel


class CircularEnv:
    """
        R=30m, Pure-RL(SAC)
    """
    # constant params
    CARSIM_DB_DIR = r"E:\CarSim2022\carsim_rl_251213"
    VEHICLE_TYPE = "normal_vehicle"
    VEHICLE_PARAMS_PATH = "../../pycarsimlib/configs/vehicle_params/C_class_Hatchback_4wd.yaml"
    REF_PATH_PARAMS_FILE = r"E:\Carsim2022\pycarsimlib-master\pycarsimlib\configs\scenario_datas\Circular_v0.csv"
    env_name = "CircularEnv"

    def __init__(self, set_obs_noise=False, carsim_manager=None):
        # 初始化carsim管理器
        self.carsim_manager = carsim_manager if carsim_manager is not None else CarsimManager(
            carsim_db_dir=self.CARSIM_DB_DIR,
            vehicle_type=self.VEHICLE_TYPE,
        )

        # road config
        self.mu_road = 0.9
        self.g = 9.8

        # Noise Configuration
        self.enable_noise = set_obs_noise
        self.obs_noise_std = {
            "XCG_TM": 0.1, "YCG_TM": 0.1, "Yaw": 0.1, "Vx": 0.1, "Vy": 0.1,
            "Beta": 0.05, "Ax": 0.02, "Ay": 0.02, "AVz": 0.05,
            "AVy_L1": 2.0, "AVy_R1": 2.0, "AVy_L2": 2.0, "AVy_R2": 2.0,
        }

        # Configuration
        self.config = self.default_config()
        self.onestep_delta_time = timedelta(seconds=1 / self.config["policy_frequency"])
        self.total_sim_step = self.config["max_steps_per_episode"]
        self.updated_time_sec = 0

        # Vehicle parameters
        self.vehicle_parameters = VehicleParams(
            mass=1600.0,
            wheel_radius=0.325,
            track_width=1.58,
            wheelbase=2.91,
            t_max_per_motor=280.0,
            torque_limits=(-280.0, 280.0),
            steer_ratio=44.12 * 33.6 / 82.5,
            num_motors=4,
            lf=1.015,
        )

        # tire model
        self.tire_model = PacejkaModel()
        # 假设前后轴载荷不发生较大变化（认为是不变的）
        self.tire_ref_load = 6374.32  # [N] carsim 中轮胎的参考载荷6500,从轮胎模型中选一个接近的
        self.Cf = self.tire_model.cornering_stiffness(self.tire_ref_load / 1000)
        self.Cr = self.tire_model.cornering_stiffness(self.tire_ref_load / 1000)

        # Observation Setup
        self.FLAG_is_normalized = False  # 是否要进行归一化
        self.param_ranges = {
            "Throttle": (0, 100),  # 已知范围0-100%
            "XCG_TM": (-100, 100),  # 假设大地坐标系下纵向位置范围
            "YCG_TM": (-100, 100),  # 假设大地坐标系下横向位置范围
            "Yaw": (-180, 180),  # 横摆角范围-180到180度
            "Pitch": (-15, 15),  # 俯仰角合理范围（根据车辆特性）
            "Roll": (-30, 30),  # 侧倾角合理范围（避免侧翻）
            "Vx": (0, 120),  # 纵向速度（单位km/h）
            "Vy": (-10, 10),  # 横向速度合理范围
            "Beta": (-30, 30),  # 质心侧偏角合理范围
            "Ax": (-10, 10),  # 纵向加速度（包含制动，单位m/s²）
            "Ay": (-8, 8),  # 横向加速度（避免侧翻的临界值）
            "Steer_SW": (-30 * self.vehicle_parameters.steer_ratio,
                         30 * self.vehicle_parameters.steer_ratio),  # 方向盘转角
            "AVz": (-100, 100),  # 横摆角速度合理范围（deg/s）
            "AVy_L1": (-1000, 1000),  # 左前轮转速（rpm，包含倒车）
            "AVy_R1": (-1000, 1000),  # 右前轮转速（rpm）
            "AVy_L2": (-1000, 1000),  # 左后轮转速（rpm）
            "AVy_R2": (-1000, 1000),  # 右后轮转速（rpm）

            # 当前点误差范围
            "curr_lat_error": (-10, 10),
            "curr_X_error": (-10, 10),
            "curr_Y_error": (-10, 10),
            "curr_V_error": (-30, 30),
            "curr_Yaw_error": (-np.pi, np.pi),
            "curr_yaw_rate_error": (-60 * deg2rad, 60 * deg2rad),

            # 新增预瞄点参数范围
            "preview_X_error": (-10, 10),
            "preview_Y_error": (-10, 10),
            "preview_V_error": (-30, 30),
            "preview_Yaw_error": (-np.pi, np.pi),
        }

        # reference state
        self.ref_horizon = 1  # 预瞄时域步数
        self.preview_distance = 5.0  # 基础预瞄距离(m)
        self.preview_points = []  # 存储当前预瞄点序列
        self.selected_features = [
            "XCG_TM", "YCG_TM", "Yaw", "Vx", "Vy",
            "Beta", "Ax", "Ay", "AVz",
            "AVy_L1", "AVy_R1", "AVy_L2", "AVy_R2",
            "curr_lat_error", "curr_X_error", "curr_Y_error",
            "curr_V_error", "curr_Yaw_error", "curr_yaw_rate_error",
            "preview_X_error", "preview_Y_error", "preview_V_error", "preview_Yaw_error"
        ]
        self.state_dim = len(self.selected_features)

        # action setup
        self.action_dim = len(self.carsim_manager.vehicle.get_import_labels())
        self.action_range = {
            "IMP_MY_OUT_D1_L": self.vehicle_parameters.torque_limits,
            "IMP_MY_OUT_D1_R": self.vehicle_parameters.torque_limits,
            "IMP_MY_OUT_D2_L": self.vehicle_parameters.torque_limits,
            "IMP_MY_OUT_D2_R": self.vehicle_parameters.torque_limits,
            "IMP_STEER_SW": (-30 * self.vehicle_parameters.steer_ratio,
                             30 * self.vehicle_parameters.steer_ratio)
        }
        self.action_bound = 1.0  # 策略网络输出的值是归一化后的值
        self.last_action = np.zeros(self.action_dim)

        # reference line
        # self.ref_speed = 60  # [km/h]
        self.ref_speed = random.randint(20, 60)  # [km/h]
        self.reference_line = ReferenceLine(ref_speed=self.ref_speed)
        try:
            # 从CSV加载参考点数据
            self.reference_line.load_from_carsimcsv(self.REF_PATH_PARAMS_FILE)
            self.reference_line.check_if_closed()  # 检查是否为闭合赛道 
            # 计算弧长、航向角和曲率
            self.reference_line.calculate_arc_length()
            self.reference_line.calculate_tangent_angle()
            self.reference_line.calculate_curvature()

        except Exception as e:
            print(f"错误：{e}")

        # reward config
        self.reward_weights = {
            "track_reward": 1.0,
            "control_smooth_reward": 1.0,
            "tire_attachment_reward": 0.0,
            "stable_reward": 1.0,
        }

        # terminal flag
        self.FLAG_is_stable = True

    @classmethod
    def default_config(cls) -> dict:
        """
        Default environment configuration.

        Can be overloaded in environment implementations, or by calling configure().
        :return: a configuration dict
        """
        return {
            "simulation_frequency": 50,  # [Hz]
            "policy_frequency": 50,  # [Hz]
            "max_steps_per_episode": 1500  # [Step]
        }

    def configure(self, config: dict) -> None:
        if config:
            self.config.update(config)

    def normalize_observed(self, observation_origin: Dict, target_features: List[str] = None):
        # 1. 处理目标特征默认值：若未指定，默认对所有参数归一化
        if target_features is None:
            target_features = list(self.param_ranges.keys())
        else:
            # 2. 合法性校验：过滤掉不存在的特征，避免程序报错
            # 只保留同时存在于target_features和param_ranges中的特征
            valid_target_features = []
            for feat in target_features:
                if feat in self.param_ranges and feat in observation_origin:
                    valid_target_features.append(feat)
                else:
                    # 可选：打印警告信息，提示无效特征
                    print(f"警告：特征{feat}不存在于参数配置或原始观测中，已自动过滤")
            target_features = valid_target_features

        # 2. 存储归一化后的值到列表（映射到[-1,1]区间）
        normalized_list = []
        for param in target_features:
            value = observation_origin[param]
            min_val, max_val = self.param_ranges[param]
            # 防止除零错误
            if max_val == min_val:
                normalized_val = 0.0
            else:
                # 核心：归一化到[-1,1]区间
                normalized_val = 2 * (value - min_val) / (max_val - min_val) - 1
            normalized_list.append(normalized_val)

        # 3. 将列表转换为numpy数组并返回（核心修改点）
        normalized = np.array(normalized_list)
        return normalized

    def apply_observation_noise(self, observed: Dict) -> Dict:
        """
        Apply Gaussian noise to observations if enabled.
        """
        if not self.enable_noise:
            return observed
            
        # Ensure we don't modify the original dict if it's referenced elsewhere (though here we likely own it)
        # But to be safe and clear
        noisy_observed = observed.copy()
        
        for key, std in self.obs_noise_std.items():
            if key in noisy_observed:
                noise = np.random.normal(0, std)
                noisy_observed[key] += noise
                
        return noisy_observed

    def reset(self):
        """
        Reset the environment to it's initial configuration
        :return: the observation of the reset state
        """
        # self.ref_speed = 60  # [km/h]
        self.ref_speed = random.randint(20, 60)  # [km/h]
        self.reference_line = ReferenceLine(ref_speed=self.ref_speed)
        try:
            # 从CSV加载参考点数据
            self.reference_line.load_from_carsimcsv(self.REF_PATH_PARAMS_FILE)
            self.reference_line.check_if_closed()  # 检查是否为闭合赛道
            # 计算弧长、航向角和曲率
            self.reference_line.calculate_arc_length()
            self.reference_line.calculate_tangent_angle()
            self.reference_line.calculate_curvature()

        except Exception as e:
            print(f"错误：{e}")

        self.carsim_manager.reset()
        # get initial observation
        zero_action = {k: 0.0 for k in self.carsim_manager.vehicle.get_import_labels()}
        observed, terminated, updated_time_sec = self.carsim_manager.step(
            action=zero_action,
            delta_time=self.onestep_delta_time
        )
        self.updated_time_sec = updated_time_sec
        if "Ax" in observed:
            observed["Ax"] *= self.g
        if "Ay" in observed:
            observed["Ay"] *= self.g
        if "Yaw" in observed:
            observed["Yaw"] = normalize_yaw(observed["Yaw"] * deg2rad) * rad2deg

        # Apply noise to observation
        observed_noise = self.apply_observation_noise(observed)
        if "Yaw" in observed_noise:
            observed_noise["Yaw"] = normalize_yaw(observed_noise["Yaw"] * deg2rad) * rad2deg

        # get ref state for noisy observation (for agent)
        ref_state_noise, proj_point_noise = self.get_ref_state(observed_noise)
        observed_noise.update(ref_state_noise)

        # get preview point state for noisy observation
        preview_state_noise = self.get_preview_point_state(observed_noise, proj_point_noise)
        observed_noise.update(preview_state_noise)

        # get ref state for clean observation (for info/reward logging)
        ref_state, proj_point = self.get_ref_state(observed)
        observed.update(ref_state)

        # get preview point state for clean observation
        preview_state = self.get_preview_point_state(observed, proj_point)
        observed.update(preview_state)

        normalized_obs = self.normalize_observed(observed_noise, self.selected_features)
        info = self._info(observed, zero_action)
        return normalized_obs, observed_noise, info

    def step(self, action):
        """
        Perform an action and step the environment dynamics.

        :param action: the action performed by the ego-vehicle
        :return: a tuple (observation, reward, terminated, truncated, info)
        """
        observed, terminated, updated_time_sec = self.carsim_manager.step(
            action=action,
            delta_time=self.onestep_delta_time
        )
        self.updated_time_sec = updated_time_sec
        if "Ax" in observed:
            observed["Ax"] *= self.g
        if "Ay" in observed:
            observed["Ay"] *= self.g
        if "Yaw" in observed:
            observed["Yaw"] = normalize_yaw(observed["Yaw"] * deg2rad) * rad2deg
        # print("before observed:", observed)
        # Apply noise to observation
        observed_noise = self.apply_observation_noise(observed)
        if "Yaw" in observed_noise:
            observed_noise["Yaw"] = normalize_yaw(observed_noise["Yaw"] * deg2rad) * rad2deg
        
        # get ref state for noisy observation
        ref_state_noise, proj_point_noise = self.get_ref_state(observed_noise)
        observed_noise.update(ref_state_noise)

        # get preview point state for noisy observation
        preview_state_noise = self.get_preview_point_state(observed_noise, proj_point_noise)
        observed_noise.update(preview_state_noise)

        # get ref state for clean observation
        ref_state, proj_point = self.get_ref_state(observed)
        observed.update(ref_state)

        # get preview point state for clean observation
        preview_state = self.get_preview_point_state(observed, proj_point)
        observed.update(preview_state)

        normalized_obs = self.normalize_observed(observed_noise, self.selected_features)
        reward = self._reward(observed, action)
        terminated = self._is_terminated(terminated, observed)
        info = self._info(observed, action)
        return normalized_obs, observed_noise, reward, terminated, info

    def get_ref_state(self, observed: Dict):
        """
            根据车辆当前位置坐标找到参考线上的投影点，并计算相应的跟踪误差
        """
        car_x = observed["XCG_TM"]
        car_y = observed["YCG_TM"]
        car_position = np.array([car_x, car_y])
        car_yaw = observed["Yaw"] * deg2rad
        car_speed = observed["Vx"]
        match_point, min_distance = self.reference_line.find_nearest_point(car_x, car_y)
        projection_point = self.reference_line.calculate_projection_by_curvature(car_x, car_y, match_point)

        # 参考横摆角速度
        yaw_rate_rads = observed["AVz"] * deg2rad
        vx_ms = np.abs(observed["Vx"] * kmh2ms)
        r_ss_max = self.mu_road * self.g / max(vx_ms, 2.0)
        if vx_ms < 5.0:
            yaw_rate_ref = 0.0
        else:
            Ku = -(self.vehicle_parameters.mass / (self.vehicle_parameters.wheelbase ** 2)) * (
                    self.vehicle_parameters.lf / (self.Cr * 2) - self.vehicle_parameters.lr / (self.Cf * 2)
            )
            # 使用上一帧的delta_f作近似
            delta_f_deg = self.last_action[-1] * self.action_range["IMP_STEER_SW"][
                1] / self.vehicle_parameters.steer_ratio
            delta_f_rad = delta_f_deg * deg2rad
            denominator = self.vehicle_parameters.wheelbase * (1.0 + Ku * vx_ms ** 2)
            yaw_rate_ref = (vx_ms / denominator) * np.tan(delta_f_rad)
            yaw_rate_ref = r_ss_max * np.tanh(yaw_rate_ref / r_ss_max)

        # 侧向偏差
        dx = car_x - projection_point.x
        dy = car_y - projection_point.y
        lateral_error = dx * np.sin(projection_point.heading) - dy * np.cos(projection_point.heading)

        ref_error = {
            "curr_lat_error": lateral_error,
            "curr_X_error": projection_point.x - car_x,
            "curr_Y_error": projection_point.y - car_y,
            "curr_V_error": projection_point.ref_speed - car_speed,
            "curr_Yaw_error": normalize_yaw(projection_point.heading - car_yaw),
            "curr_yaw_rate_error": yaw_rate_ref - yaw_rate_rads,
        }

        return ref_error, projection_point

    def get_preview_point_state(self, observed: Dict, projection_point: ReferencePoint):
        current_speed = observed["Vx"] * kmh2ms
        dynamic_distance = self.preview_distance + max(0, current_speed * 0.2)
        target_s = dynamic_distance + projection_point.s
        target_s = target_s % self.reference_line.total_length
        match_preview_point = self.reference_line.find_nearest_point_by_s(target_s)

        car_x = observed["XCG_TM"]
        car_y = observed["YCG_TM"]
        car_yaw = observed["Yaw"] * deg2rad
        car_speed = np.sqrt(observed["Vx"] ** 2 + observed["Vy"] ** 2)

        preview_error = {
            "preview_X_error": match_preview_point.x - car_x,
            "preview_Y_error": match_preview_point.y - car_y,
            "preview_V_error": match_preview_point.ref_speed - car_speed,
            "preview_Yaw_error": normalize_yaw(match_preview_point.heading - car_yaw),
        }

        return preview_error

    def _info(self, obs, action):
        """
        Return a dictionary of additional information

        :param obs: current observation
        :param action: current action
        :return: info dict
        """
        info = {
            "obs": obs,
            "action": action
        }
        try:
            info["rewards"] = self._reward_info(obs, action)
        except NotImplementedError:
            pass
        return info

    def _reward(self, observation, action):
        """
        Return the reward associated with performing a given action and ending up in the current state.

        :param action: the last action performed
        :return: the reward
        """
        rewards = {
            "track_reward": self.tracking_reward(observation),
            "control_smooth_reward": self.control_smooth_reward(action),
            "tire_attachment_reward": self.tire_attachment_reward(observation, action),
            "stable_reward": self.stable_reward(observation),
        }
        valid_weights = [self.reward_weights.get(name, 0.0) for name in rewards.keys()]
        weight_sum = sum(valid_weights)
        normalized_weights = [w / weight_sum for w in valid_weights]

        total_reward = sum(r * w for r, w in zip(rewards.values(), normalized_weights))
        return total_reward

    def _reward_info(self, observation, action):
        """
        Returns a multi-objective vector of rewards.

        If implemented, this reward vector should be aggregated into a scalar in _reward().
        This vector value should only be returned inside the info dict.

        :param action: the last action performed
        :return: a dict of {'reward_name': reward_value}
        """
        return {
            "track_reward": self.tracking_reward(observation),
            "control_smooth_reward": self.control_smooth_reward(action),
            "tire_attachment_reward": self.tire_attachment_reward(observation, action),
            "stable_reward": self.stable_reward(observation),
        }

    def tracking_reward(self, obs):
        normalized_errors = np.array([
            obs["curr_X_error"] / self.param_ranges["curr_X_error"][1],
            obs["curr_Y_error"] / self.param_ranges["curr_Y_error"][1],
            obs["curr_lat_error"] / self.param_ranges["curr_lat_error"][1],
            obs["curr_Yaw_error"] / self.param_ranges["curr_Yaw_error"][1],
            obs["curr_V_error"] / self.param_ranges["curr_V_error"][1],
            obs["curr_yaw_rate_error"] / self.param_ranges["curr_yaw_rate_error"][1],
            # preview point track error
            # obs["preview_X_error"] / self.param_ranges["preview_X_error"][1],
            # obs["preview_Y_error"] / self.param_ranges["preview_Y_error"][1],
            # obs["preview_Yaw_error"] / self.param_ranges["preview_Yaw_error"][1]
        ])

        diff_weights = np.array([1.0, 1.0, 4.0, 5.0, 3.0, 3.0])
        diff_weights = diff_weights / diff_weights.sum()
        weighted_penalty = np.sum(diff_weights * np.abs(normalized_errors))

        alpha = 15.0
        raw_track_reward = np.exp(-alpha * weighted_penalty)

        return np.clip(raw_track_reward, 0.0, 1.0)

    def control_smooth_reward(self, action):
        curr_action = np.array([
            action["IMP_MY_OUT_D1_L"] / self.action_range["IMP_MY_OUT_D1_L"][1],
            action["IMP_MY_OUT_D1_R"] / self.action_range["IMP_MY_OUT_D1_R"][1],
            action["IMP_MY_OUT_D2_L"] / self.action_range["IMP_MY_OUT_D2_L"][1],
            action["IMP_MY_OUT_D2_R"] / self.action_range["IMP_MY_OUT_D2_R"][1],
            action["IMP_STEER_SW"] / self.action_range["IMP_STEER_SW"][1],
        ])
        last_action = np.array(self.last_action)
        delta_action = np.abs(curr_action - last_action)

        # 时间突变惩罚（核心：惩罚相邻时刻动作跳变，保证平滑性）
        time_del_weights = np.array([1.0, 1.0, 1.0, 1.0, 6.0])
        time_del_weights = time_del_weights / time_del_weights.sum()
        time_change_penalty = np.sum(time_del_weights * (delta_action ** 2 + 2 * delta_action))

        # 能耗/控制幅值惩罚（惩罚过大控制量，降低能耗+减少机械磨损）
        amp_weights = np.array([1.0, 1.0, 1.0, 1.0, 6.0])
        amp_weights = amp_weights / amp_weights.sum()
        energy_amp_penalty = np.sum(amp_weights * np.abs(curr_action))

        # 电机左右对称性约束
        sym_penalty = (
                np.abs(curr_action[0] - curr_action[1]) +
                np.abs(curr_action[2] - curr_action[3])
        )

        all_weights = np.array([1, 1, 1])
        all_weights = all_weights / all_weights.sum()
        all_penalty = -np.sum(all_weights * np.array([
            time_change_penalty,
            energy_amp_penalty,
            sym_penalty
        ]))
        return np.clip(all_penalty, -1.0, 0.0)

    def stable_reward(self, observed):
        beta = observed["Beta"] * deg2rad  # 质心侧偏角
        yaw_rate_rads = observed["AVz"] * deg2rad  # 横摆角速度
        vx_ms = np.abs(observed["Vx"] * kmh2ms)
        r_ss_max = self.mu_road * self.g / max(vx_ms, 2.0)
        alpha_rear_peak = np.arctan(
            3 * self.mu_road * self.vehicle_parameters.mass * self.g * self.vehicle_parameters.lf
            / self.Cr / self.vehicle_parameters.wheelbase
        )
        beta_limit_max = np.abs(alpha_rear_peak) + self.vehicle_parameters.lr * yaw_rate_rads / vx_ms
        beta_limit_min = -np.abs(alpha_rear_peak) + self.vehicle_parameters.lr * yaw_rate_rads / vx_ms

        # beta 约束
        if beta > beta_limit_max:
            beta_violation = np.abs(beta - beta_limit_max) / (alpha_rear_peak + 1e-3)
        elif beta < beta_limit_min:
            beta_violation = np.abs(beta_limit_min - beta) / (alpha_rear_peak + 1e-3)
        else:
            beta_violation = 0.0

        over_threshold = 0.05
        # yaw rate 约束
        r_violation = max(0.0, (np.abs(yaw_rate_rads) - r_ss_max) / (r_ss_max + 1e-3))

        if r_violation < over_threshold and beta_violation < over_threshold:
            self.FLAG_is_stable = True
            return 0.0
        else:
            reward_beta = -beta_violation
            reward_r = -r_violation
            stable_reward = 0.5 * reward_beta + 0.5 * reward_r
            if beta_violation > 1 or r_violation > 1:
                self.FLAG_is_stable = False
            return float(np.clip(stable_reward, -1.0, 0.0))

    def tire_attachment_reward(self, observed, action):
        ax = observed["Ax"]
        ay = observed["Ay"]

        # 计算各轮垂向载荷Fz
        # ---------- 1. 垂向载荷 ----------
        Fzfl, Fzfr, Fzrl, Fzrr = self.calculate_vertical_loads_each_wheel(ax, ay)
        Fz_list = [Fzfl, Fzfr, Fzrl, Fzrr]

        # ---------- 2. 车辆状态 ----------
        vx_ms = np.abs(observed["Vx"] * kmh2ms)
        yaw_rate_rads = observed["AVz"] * deg2rad
        beta = observed["Beta"] * deg2rad

        # ---------- 3. 前轮转角 ----------
        delta_f_rad = action["IMP_STEER_SW"] / self.vehicle_parameters.steer_ratio * deg2rad

        # ---------- 4. 侧偏角 ----------
        alphas = self.calculate_slip_angle_each_wheel(
            vx_ms, delta_f_rad, yaw_rate_rads, beta
        )

        # ---------- 5. 滑移率 ----------
        omegas = np.array([
            observed["AVy_L1"],
            observed["AVy_R1"],
            observed["AVy_L2"],
            observed["AVy_R2"]
        ]) * rpm2rads
        slips = self.calculate_slip_rate_each_wheel(vx_ms, *omegas)
        # print(Fz_list)

        # ---------- 6. Magic Formula 轮胎力 ----------
        Fx_list, Fy_list = [], []
        for slip, alpha, Fz in zip(slips, alphas, Fz_list):
            Fx = self.tire_model.longitudinal_force(slip, Fz / 1000.0) * 1000.0
            Fy = self.tire_model.lateral_force(alpha * rad2deg, Fz / 1000.0) * 1000.0
            Fx_list.append(Fx)
            Fy_list.append(Fy)

        all_rewards = []
        k = 2
        for Fx, Fy, Fz in zip(Fx_list, Fy_list, Fz_list):
            if abs(Fz) < 100:
                return -2.0
            xi = (Fx / (self.mu_road * Fz)) ** 2 + (Fy / (self.mu_road * Fz)) ** 2
            if xi <= 1.0:
                reward = 1.0
            else:
                reward = -np.exp(k * (xi - 1.0))
            all_rewards.append(reward)
        tire_attachment_reward = np.mean(all_rewards)
        return tire_attachment_reward

    def calculate_slip_rate_each_wheel(self, vx, omega_fl, omega_fr, omega_rl, omega_rr):
        R = self.vehicle_parameters.wheel_radius  # 车轮滚动半径 (m)

        # 定义单个车轮的滑移率计算逻辑（复用函数）
        def _slip_rate(omega, vw):
            omegaR = omega * R
            if vw < omegaR:
                return (omegaR - vw) / (omegaR + 1e-6)
            else:
                return (vw - omegaR) / (vw + 1e-6)

        # 计算每个车轮的滑移率
        slip_fl = _slip_rate(omega_fl, vx)
        slip_fr = _slip_rate(omega_fr, vx)
        slip_rl = _slip_rate(omega_rl, vx)
        slip_rr = _slip_rate(omega_rr, vx)
        return slip_fl, slip_fr, slip_rl, slip_rr

    def calculate_slip_angle_each_wheel(self, vx, delta_f, yaw_rate_rads, beta_rads):
        l_f = self.vehicle_parameters.lf  # 质心到前轴距离 (m)
        l_r = self.vehicle_parameters.lr  # 质心到后轴距离 (m)

        alpha_fl = beta_rads + l_f * yaw_rate_rads / (vx + 1e-6) - delta_f
        alpha_fr = beta_rads + l_f * yaw_rate_rads / (vx + 1e-6) - delta_f
        alpha_rl = beta_rads - l_r * yaw_rate_rads / (vx + 1e-6)
        alpha_rr = beta_rads - l_r * yaw_rate_rads / (vx + 1e-6)

        return alpha_fl, alpha_fr, alpha_rl, alpha_rr

    def calculate_vertical_loads_each_wheel(self, ax, ay):
        """
        根据公式计算各车轮垂向载荷
        参数:
            ax: 纵向加速度 (m/s²，加速为正，制动为负)
            ay: 侧向加速度 (m/s²，右转向为正，左转向为负)
        返回:
            字典，包含各车轮垂向载荷 (N)
        """
        m = self.vehicle_parameters.mass  # 车辆总质量 (kg)
        g = self.g  # 重力加速度 (m/s²，通常取9.81)
        l_f = self.vehicle_parameters.lf  # 质心到前轴距离 (m)
        l_r = self.vehicle_parameters.lr  # 质心到后轴距离 (m)
        wheel_base = self.vehicle_parameters.wheelbase  # 轴距 (m)
        h = self.vehicle_parameters.cg_height  # 质心高度 (m)
        b_f = self.vehicle_parameters.bf  # 前轴轮距 (m)
        b_r = self.vehicle_parameters.br  # 后轴轮距 (m)

        # 左前车轮 (Ffl)
        Fzfl = (m * g * l_r) / (2 * wheel_base) - (m * ax * h) / (2 * wheel_base) - (m * ay * l_r * h) / (
                b_f * wheel_base)
        # 右前车轮 (Ffr)
        Fzfr = (m * g * l_r) / (2 * wheel_base) - (m * ax * h) / (2 * wheel_base) + (m * ay * l_r * h) / (
                b_f * wheel_base)
        # 左后车轮 (Fzl)
        Fzrl = (m * g * l_f) / (2 * wheel_base) + (m * ax * h) / (2 * wheel_base) - (m * ay * l_f * h) / (
                b_r * wheel_base)
        # 右后车轮 (Fzr)
        Fzrr = (m * g * l_f) / (2 * wheel_base) + (m * ax * h) / (2 * wheel_base) + (m * ay * l_f * h) / (
                b_r * wheel_base)

        # 返回各车轮垂向载荷（确保载荷非负，实际中若为负需处理离地情况）
        return max(Fzfl, 0.0), max(Fzfr, 0.0), max(Fzrl, 0.0), max(Fzrr, 0.0)

    def _is_terminated(self, origin_terminated, observed) -> bool:
        """
        Check whether the current state is a terminal state

        :return:is the state terminal
        """
        if origin_terminated:
            return True

        vx_ms = np.abs(observed["Vx"] * kmh2ms)
        if vx_ms < -2.0:
            return True

        # 计算跟踪误差
        if observed["curr_lat_error"] > 10.0:
            return True

        # 失稳
        if not self.FLAG_is_stable:
            return True

        # 侧翻风险（侧倾角过大）
        if abs(observed["Roll"]) > 20:
            return True

        return False

    def map_action_to_real(self, action):
        """
        将[-1,1]区间的标准化action映射到action_range定义的真实物理范围
        :param action: 标准化动作，长度为5的列表/ndarray/tensor，范围[-1,1]
        :return: 真实动作字典，键与control_inputs/action_range一致
        """
        # 确保action与控制量顺序一致（关键：与action_range的键一一对应）
        action_keys = list(self.action_range.keys())
        # 校验动作长度匹配
        if len(action) != len(action_keys):
            raise ValueError(f"动作长度{len(action)}与控制量数量{len(action_keys)}不匹配！")

        real_action_dict = {}
        for idx, key in enumerate(action_keys):
            # 获取当前控制量的真实上下限
            min_real, max_real = self.action_range[key]
            # 获取标准化动作值（若为torch tensor，先转为numpy/float）
            action_norm = action[idx]
            if hasattr(action_norm, "detach"):
                action_norm = action_norm.detach().cpu().item()  # 处理torch tensor类型
            else:
                action_norm = float(action_norm)  # 处理列表/ndarray类型

            # 核心：反向Min-Max归一化，映射到真实范围
            # 步骤1：[-1,1] -> [0,1]
            action_01 = (action_norm + 1) / 2
            # 步骤2：[0,1] -> [min_real, max_real]
            real_action = action_01 * (max_real - min_real) + min_real

            # 存入真实动作字典
            real_action_dict[key] = real_action

        return real_action_dict

    def map_real_to_action(self, real_action_dict):
        """
        将真实物理控制量映射回标准化的[-1,1]动作空间
        :param real_action_dict: 真实动作字典，键必须与 self.action_range.keys() 一致
        :return: 标准化动作 ndarray，shape=(len(action_range),)，值域[-1,1]
        """
        action_keys = list(self.action_range.keys())
        normalized_actions = []

        for key in action_keys:
            if key not in real_action_dict:
                raise KeyError(f"real_action_dict 缺少键 '{key}'，期望键: {action_keys}")

            min_real, max_real = self.action_range[key]
            real_val = float(real_action_dict[key])

            # 防止除零（虽然通常不会发生）
            if max_real == min_real:
                norm_val = 0.0
            else:
                # [min_real, max_real] -> [0,1]
                action_01 = (real_val - min_real) / (max_real - min_real)
                # [0,1] -> [-1,1]
                norm_val = action_01 * 2 - 1

            # 可选：数值裁剪，防止浮点误差导致略超界
            norm_val = np.clip(norm_val, -1.0, 1.0)
            normalized_actions.append(norm_val)

        return np.array(normalized_actions, dtype=np.float32)
