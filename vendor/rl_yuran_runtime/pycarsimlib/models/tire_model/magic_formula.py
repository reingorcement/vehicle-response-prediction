import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yaml

plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认中文字体（黑体）
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为方块的问题


class TireMagicFormula:
    """车辆轮胎魔术公式类，支持高/低附着路面、前后轮参数切换, 杨博的论文"""

    def __init__(self, S_h=0.0, S_v=0.0):
        """
        初始化魔术公式类
        :param S_h: 水平偏移量
        :param S_v: 垂直偏移量
        """

        # 纯侧偏工况下侧向力魔术公式轮胎模型参数
        self.tire_parameters = [1.4233, -5.3e-05, 1.2139, -58435.8, 5517.4, 0, -5.3e-04, 0.9563]
        self.nominal_road_mu = 1.0  # 名义侧向峰值路面附着系数
        self.nominal_Fz = 3722  # 名义垂直载荷 [N]

        # 纯侧偏工况
        self.C = self.tire_parameters[0]
        self.D = self.tire_parameters[1] * self.nominal_Fz ** 2 + self.tire_parameters[2] * self.nominal_Fz
        self.B = self.tire_parameters[3] * np.sin(2 * np.arctan(self.nominal_Fz / self.tire_parameters[4])) / (
                self.C * self.D)
        self.E = self.tire_parameters[6] * self.nominal_Fz + self.tire_parameters[7]

        self.S_h = S_h  # 水平偏移
        self.S_v = S_v  # 垂直偏移

    def calculate_nominal_force(self, x_raw):
        """
        计算名义轮胎力（纵向力/侧向力）
        :param x_raw: 原始输入变量（侧偏角α或滑移率λ，单位：rad） 等效侧偏角
        :return: 轮胎输出力（N）
        """
        # 输入变量偏移修正
        x = x_raw - self.S_h
        # 魔术公式核心计算
        term1 = self.B * x
        term2 = term1 - self.E * (term1 - np.arctan(term1))
        term3 = self.C * np.arctan(term2)
        force = self.D * np.sin(term3) + self.S_v
        return force

    def calculate_force(self, road_mu, Fz, alpha):
        """
        计算轮胎侧向力
        :param road_mu: 实际道路附着系数
        :param Fz: 垂直载荷
        :param alpha: 侧偏角
        :return: 轮胎输出力（N）
        """
        # 计算名义侧偏刚度
        C_nominal = self.tire_parameters[3] * np.sin(2 * np.arctan(self.nominal_Fz / self.tire_parameters[4]))
        # 计算实际侧偏刚度
        C_real = self.tire_parameters[3] * np.sin(2 * np.arctan(Fz / self.tire_parameters[4]))
        # 计算等效侧偏角
        alpha_equal = C_real / C_nominal * self.nominal_Fz * self.nominal_road_mu / road_mu / Fz * alpha
        # 返回实际轮胎侧向力
        return Fz * road_mu / self.nominal_Fz / self.nominal_road_mu * self.calculate_nominal_force(alpha_equal)

    def calculate_cornering_stiffness(self, Fz):
        """
        单独计算实际侧偏刚度（依赖实际垂直载荷Fz）
        :param Fz: 实际垂直载荷 (N)
        :return: 实际侧偏刚度 C_real (N/rad)
        """
        # 提取原代码中的实际侧偏刚度计算逻辑
        C_real = self.tire_parameters[3] * np.sin(2 * np.arctan(Fz / self.tire_parameters[4]))
        return C_real


class PacejkaModel:
    """
    基于 CarSim 轮胎参数拟合的 Pacejka 魔术公式横向力模型。
    """

    def __init__(self):
        # 横向力轮胎参数 [b0 ~ b8]，其中 b8 为默认外倾角（仅作参考）
        self.lat_tire_parameters = (
            2.2132,  # b0: Shape factor C
            -0.0097,  # b1: D(Fz) 二次项系数
            1.0226,  # b2: D(Fz) 一次项系数
            4.5110,  # b3: 刚度幅值（用于 B 计算）
            26.5993,  # b4: Fz 缩放因子（用于 arctan 中）
            -0.0944,  # b5: 外倾角对刚度的影响
            -0.0003,  # b6: 曲率因子 E 的 Fz 系数
            1.0048,  # b7: 曲率因子 E 的常数项
            -1.0325  # b8: 默认外倾角（仅作参考，实际由输入 camber 决定）
        )
        # 解包参数，提高可读性
        (self.b0, self.b1, self.b2, self.b3,
         self.b4, self.b5, self.b6, self.b7, self.camber) = self.lat_tire_parameters

        # 纵向力轮胎参数
        # 纵向力轮胎参数 [c0 ~ c8]
        self.lon_tire_parameters = (
            1.3997,  # a0: 形状因子 C
            -0.0096,  # a1: D(Fz) 二次项系数
            1.0209,  # a2: D(Fz) 一次项系数
            1.5369,  # a3: 刚度幅值（用于 B 计算）
            31.1365,  # a4: Fz 缩放因子（用于 arctan 中）
            0.0509,  # a5: 影响因子
            -0.0011,  # a6: 曲率因子 E 的 Fz 系数
            0.0199,  # a7: 曲率因子 E 的常数项
            0.4692  # a8: 附加参数
        )
        (self.a0, self.a1, self.a2, self.a3, self.a4,
         self.a5, self.a6, self.a7, self.a8) = self.lon_tire_parameters

        self.nominal_Fz = 6374.32
        self.nominal_mu = 1.0

    def _compute_lat_pacejka_factors(self, Fz):
        """计算 Pacejka 公式中的 B, C, D, E 因子（内部使用）"""
        D = self.b1 * Fz ** 2 + self.b2 * Fz  # 峰值因子
        C = self.b0  # 形状因子
        E = self.b6 * Fz + self.b7  # 曲率因子
        B = (self.b3 * np.sin(2.0 * np.arctan(Fz / self.b4)) *
             (1.0 - self.b5 * self.camber)) / (C * D + 1e-12)  # 刚度因子
        return B, C, D, E

    def _compute_lon_pacejka_factors(self, Fz):
        """计算纵向力Pacejka公式中的B, C, D, E因子"""
        D = self.a1 * Fz ** 2 + self.a2 * Fz  # 峰值因子（纵向力）
        C = self.a0  # 形状因子（纵向力）
        E = self.a6 * Fz ** 2 + self.a7 * Fz + self.a8 # 曲率因子（纵向力）
        # 刚度因子（纵向力）
        B = (self.a3 * Fz ** 2 + self.a4 * Fz) / (np.exp(self.a5 * Fz) * C * D + 1e-12)
        return B, C, D, E

    def lateral_force(self, alpha, Fz):
        """
        使用 Pacejka 魔术公式计算轮胎横向力 Fy。

        Parameters
        ----------
        alpha : float or ndarray
            侧偏角 [deg]
        Fz : float or ndarray
            垂向载荷 [kN]，应为正值
        camber : float or ndarray, optional
            外倾角 [def]

        Returns
        -------
        Fy : float or ndarray
            横向力 [kN]
        """
        B, C, D, E = self._compute_lat_pacejka_factors(Fz)

        Fy = D * np.sin(
            C * np.arctan(
                B * alpha - E * (B * alpha - np.arctan(B * alpha))
            ))

        return Fy

    def longitudinal_force(self, lambda_, Fz):
        """
        计算轮胎纵向力Fx（kN）

        Parameters
        ----------
        lambda_ : float or ndarray
            滑移率（%）
        Fz : float or ndarray
            垂向载荷 [kN]

        Returns
        -------
        Fx : float or ndarray
            纵向力 [kN]
        """
        B, C, D, E = self._compute_lon_pacejka_factors(Fz)
        Fx = D * np.sin(
            C * np.arctan(
                B * lambda_ - E * (B * lambda_ - np.arctan(B * lambda_))
            ))
        return Fx

    def cornering_stiffness(self, Fz, road_mu=None, mu_exponent=0.7):
        """
        计算侧偏刚度 K_alpha = dFy/dα |_{α=0} ≈ B * C * D  [N/rad]
        并按经验公式缩放：C_μ = C_ref * (μ/μ_ref)^n

        Parameters
        ----------
        Fz : float or ndarray
            垂向载荷 [kN]
        road_mu : float or ndarray, optional
            当前路面附着系数 μ；默认使用 nominal_mu
        mu_exponent : float, optional
            经验公式中的指数 n（常见范围约 0.5~0.8）

        Returns
        -------
        K_alpha : float or ndarray
            侧偏刚度 [N/rad]
        """
        B, C, D, _ = self._compute_lat_pacejka_factors(Fz)
        K_kN_per_deg = B * C * D
        K_ref_N_per_rad = K_kN_per_deg * 1000.0 * (180.0 / np.pi)

        if road_mu is None:
            road_mu = self.nominal_mu
        mu_ratio = np.maximum(np.asarray(road_mu, dtype=float), 0.0) / (self.nominal_mu + 1e-12)
        mu_scale = np.power(mu_ratio, mu_exponent)

        return K_ref_N_per_rad * mu_scale


def main():
    vehicle_params_file_path = "../../configs/vehicle_params/C_class_Hatchback_4wd.yaml"
    with open(vehicle_params_file_path, 'r', encoding='utf-8') as f:
        try:
            # 加载YAML内容为Python字典
            vehicle_data = yaml.safe_load(f)

        except yaml.YAMLError as e:
            print(f"加载YAML文件出错: {e}")

    # ===================== 0. 车辆与轮胎参数（非线性） =====================
    m = 1600.0  # 车辆质量 (kg)
    wheel_base = vehicle_data['SUSPENSION_GEOMETRY_AND_INERTIA']['AXLE_2']['LX_AXLE'] / 1000  # 轴距 (m)
    lf = vehicle_data['SPRUNG_MASS']['LX_CG_SU'] / 1000  # 前轴到质心距离 (m)
    lr = wheel_base - lf  # 后轴到质心距离 (m)
    road_mu_high = 0.9  # 路面附着系数
    road_mu_low = 0.6  # 路面附着系数

    Fz_f = m * 9.8 * lr / wheel_base  # 前轴垂直载荷 (N)
    Fz_r = m * 9.8 * lf / wheel_base  # 后轴垂直载荷 (N)

    # ===================== 1. 初始化不同配置的魔术公式实例 =====================
    # 高附着路面-前轮
    tire_high_front = TireMagicFormula()
    # 高附着路面-后轮
    tire_high_rear = TireMagicFormula()
    # 低附着路面-前轮
    tire_low_front = TireMagicFormula()
    # 低附着路面-后轮
    tire_low_rear = TireMagicFormula()

    # ===================== 2. 生成输入变量（侧偏角α，范围：-0.5~0.5 rad） =====================
    alpha = np.linspace(-0.5, 0.5, 200)  # 侧偏角（转换为角度约-28.6°~28.6°）

    # ===================== 3. 计算不同配置下的侧向力 =====================
    force_high_front = tire_high_front.calculate_force(road_mu_high, Fz_f, alpha)
    force_high_rear = tire_high_rear.calculate_force(road_mu_high, Fz_r, alpha)
    force_low_front = tire_low_front.calculate_force(road_mu_low, Fz_f, alpha)
    force_low_rear = tire_low_rear.calculate_force(road_mu_low, Fz_r, alpha)

    # ===================== 4. 可视化对比 =====================
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    plt.figure(figsize=(12, 8))

    # 绘制各配置曲线
    plt.plot(alpha * 180 / np.pi, force_high_front, 'r-', linewidth=2, label='高附着-前轮')
    plt.plot(alpha * 180 / np.pi, force_high_rear, 'r--', linewidth=2, label='高附着-后轮')
    plt.plot(alpha * 180 / np.pi, force_low_front, 'b-', linewidth=2, label='低附着-前轮')
    plt.plot(alpha * 180 / np.pi, force_low_rear, 'b--', linewidth=2, label='低附着-后轮')

    # 图表配置
    plt.xlabel('侧偏角 (°)', fontsize=12)
    plt.ylabel('侧向力 (N)', fontsize=12)
    plt.title('不同路面+车轮位置的魔术公式侧向力对比', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.show()


def validate_carsim_lateral():
    try:
        df = pd.read_excel(
            r'E:\Carsim2022\pycarsimlib-master\pycarsimlib\scripts\matlab_magic_formula\TireFy_a3dbd701-dd04-4bbe-ae9d-4f8143ca326f.xlsx',
            header=None
        )
    except ImportError as e:
        print("缺少 openpyxl，请运行: pip install openpyxl")
        return
    except Exception as e:
        print("读取 Excel 失败:", e)
        return

    Fz_raw = df.iloc[0, 1:].values.astype(float)  # [N]
    alpha_deg = df.iloc[1:, 0].values.astype(float)  # [deg]
    Fy_raw = df.iloc[1:, 1:].values.astype(float)  # [N]

    # 转为 kN 用于绘图
    Fz_kNs = Fz_raw / 1000.0
    Fy_kN = Fy_raw / 1000.0

    tire = PacejkaModel()

    Fy_fit_kN = np.zeros_like(Fy_kN)

    for j in range(len(Fz_kNs)):
        Fz_kN = Fz_kNs[j]
        Fy_N = tire.lateral_force(alpha_deg, Fz_kN)
        Fy_fit_kN[:, j] = Fy_N
        print(tire.cornering_stiffness(Fz_kN))
    # -----------------------------
    # 绘图：所有工况画在一张图上
    # -----------------------------
    plt.figure(figsize=(10, 7))

    colors = plt.cm.tab10(np.linspace(0, 1, len(Fz_kNs)))  # 自动分配颜色

    for j in range(len(Fz_kNs)):
        plt.plot(alpha_deg, Fy_kN[:, j], 'o', color=colors[j], markersize=4,
                 label=f'CarSim Fz={Fz_kNs[j]:.1f} kN')
        plt.plot(alpha_deg, Fy_fit_kN[:, j], '-', color=colors[j], linewidth=2,
                 label=f'Fit Fz={Fz_kNs[j]:.1f} kN')

    plt.xlabel('侧偏角 α (deg)', fontsize=12)
    plt.ylabel('横向力 Fy (kN)', fontsize=12)
    plt.title('Pacejka 魔术公式横向力拟合验证（所有工况叠加）', fontsize=14, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')  # 图例放右边避免遮挡
    plt.tight_layout()
    plt.show()


def validate_carsim_longitudinal():
    try:
        df = pd.read_excel(
            r'E:\Carsim2022\pycarsimlib-master\pycarsimlib\scripts\matlab_magic_formula\TireFx_912f5e84-bc6f-4cb3-a08e-430ac38b921c.xlsx',
            header=None
        )
    except ImportError as e:
        print("缺少 openpyxl，请运行: pip install openpyxl")
        return
    except Exception as e:
        print("读取 Excel 失败:", e)
        return

    Fz_raw = df.iloc[0, 1:].values.astype(float)  # [N]
    lamda = df.iloc[1:, 0].values.astype(float)  #
    Fx_raw = df.iloc[1:, 1:].values.astype(float)  # [N]

    # 转为 kN 用于绘图
    Fz_kNs = Fz_raw / 1000.0
    Fx_kN = Fx_raw / 1000.0

    tire = PacejkaModel()

    Fx_fit_kN = np.zeros_like(Fx_kN)

    for j in range(len(Fz_kNs)):
        Fz_kN = Fz_kNs[j]
        Fx_N = tire.longitudinal_force(lamda, Fz_kN)
        Fx_fit_kN[:, j] = Fx_N
        print(tire.cornering_stiffness(Fz_kN))
    # -----------------------------
    # 绘图：所有工况画在一张图上
    # -----------------------------
    plt.figure(figsize=(10, 7))

    colors = plt.cm.tab10(np.linspace(0, 1, len(Fz_kNs)))  # 自动分配颜色

    for j in range(len(Fz_kNs)):
        plt.plot(lamda, Fx_kN[:, j], 'o', color=colors[j], markersize=4,
                 label=f'CarSim Fz={Fz_kNs[j]:.1f} kN')
        plt.plot(lamda, Fx_fit_kN[:, j], '-', color=colors[j], linewidth=2,
                 label=f'Fit Fz={Fz_kNs[j]:.1f} kN')

    plt.xlabel('滑移率lambda', fontsize=12)
    plt.ylabel('纵向力 Fy (kN)', fontsize=12)
    plt.title('Pacejka 魔术公式纵向力拟合验证（所有工况叠加）', fontsize=14, fontweight='bold')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')  # 图例放右边避免遮挡
    plt.tight_layout()
    plt.show()


def plot_slip_stiffness_vertical_load():
    Fz = np.linspace(0, 30, 100)
    tire = PacejkaModel()
    cornering_stiffness = tire.b3 * np.sin(2 * np.arctan(Fz / tire.b4)) * 1000.0 * (180.0 / np.pi)
    plt.plot(Fz, cornering_stiffness)
    plt.show()


if __name__ == '__main__':
    # main()
    # validate_carsim_lateral()
    # validate_carsim_longitudinal()
    plot_slip_stiffness_vertical_load()
