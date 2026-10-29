""" normal vehicle model """
import os
from rich import print
from rich.panel import Panel
from rich.text import Text
from pycarsimlib.logger import initialize_logging

logger = initialize_logging(__name__)


class NormalVehicle:
    """ class to define normal vehicle model """

    def __init__(self, mode: str = "normal") -> None:
        logger.info("Vehicle type : NormalVehicle")
        self.mode = mode
        self._define_import_params()
        self._define_export_params()
        self.echo_command_for_carsim_gui()

    def _define_import_params(self):
        """定义控制输入参数（import）- 发送给CarSim的扭矩控制指令"""
        self.import_label_array = [
            "IMP_MY_OUT_D1_L",  # 左前轮电机输出扭矩指令 (Nm)，D1代表前轴（Drive Axle 1），L为左侧
            "IMP_MY_OUT_D1_R",  # 右前轮电机输出扭矩指令 (Nm)，D1代表前轴，R为右侧
            "IMP_MY_OUT_D2_L",  # 左后轮电机输出扭矩指令 (Nm)，D2代表后轴（Drive Axle 2），L为左侧
            "IMP_MY_OUT_D2_R",  # 右后轮电机输出扭矩指令 (Nm)，D2代表后轴，R为右侧
            "IMP_STEER_SW"
        ]

    def _define_export_params(self):
        """定义需要观测的输出参数（export）- 从CarSim读取的车辆状态量"""
        base_export_labels = [
            "Throttle",  # 油门踏板开度 (%)，0-100对应驾驶员加速需求
            "XCG_TM",  # 车辆质心X向位置 (m)，大地坐标系下纵向位置
            "YCG_TM",  # 车辆质心Y向位置 (m)，大地坐标系下横向位置
            "Yaw",  # 车辆横摆角 (deg)，绕垂直轴旋转角度，航向角
            "Pitch",  # 车辆俯仰角 (deg)，绕横向轴旋转角度，反映抬头/低头姿态
            "Roll",  # 车辆侧倾角 (deg)，绕纵向轴旋转角度，转弯时侧倾程度
            "Vx",  # 车辆纵向速度 (km/h)，沿车辆纵轴前进/后退速度
            "Vy",  # 车辆横向速度 (km/h)，沿车辆横轴侧滑速度
            "Beta",  # 质心侧偏角 (deg)，速度矢量与车辆纵轴夹角，稳定性核心指标
            "Ax",  # 纵向加速度 (m/s²)，沿车辆纵轴加速/制动加速度
            "Ay",  # 横向加速度 (m/s²)，沿车辆横轴离心加速度，关联侧翻风险
            "Steer_SW",  # 方向盘转角 (deg)，驾驶员输入的转向指令角度
            "AVz",  # 横摆角速度 (deg/s)，绕垂直轴旋转角速度，转向动态指标
            "AVy_L1",  # 左前轮转速 (rpm)，L1=Left Front Wheel，轮端转速
            "AVy_R1",  # 右前轮转速 (rpm)，R1=Right Front Wheel，轮端转速
            "AVy_L2",  # 左后轮转速 (rpm)，L2=Left Rear Wheel，轮端转速
            "AVy_R2",  # 右后轮转速 (rpm)，R2=Right Rear Wheel，轮端转速
        ]

        if self.mode == "normal":
            self.export_label_array = base_export_labels
            return

        if self.mode == "privileged_learning":
            privileged_tire_force_labels = [
                "FX_L1",  # 左前轮纵向轮胎力 (N)
                "FX_R1",  # 右前轮纵向轮胎力 (N)
                "FX_L2",  # 左后轮纵向轮胎力 (N)
                "FX_R2",  # 右后轮纵向轮胎力 (N)
                "FY_L1",  # 左前轮侧向轮胎力 (N)
                "FY_R1",  # 右前轮侧向轮胎力 (N)
                "FY_L2",  # 左后轮侧向轮胎力 (N)
                "FY_R2",  # 右后轮侧向轮胎力 (N)
                "FZ_L1",  # 左前轮垂向轮胎力 (N)
                "FZ_R1",  # 右前轮垂向轮胎力 (N)
                "FZ_L2",  # 左后轮垂向轮胎力 (N)
                "FZ_R2",  # 右后轮垂向轮胎力 (N)
                "Alpha_L1",  # 左前轮侧偏角 (deg)
                "Alpha_R1",  # 右前轮侧偏角 (deg)
                "Alpha_L2",  # 左后轮侧偏角 (deg)
                "Alpha_R2",  # 右后轮侧偏角 (deg)
                "Kappa_L1",  # 左前轮纵向滑移率 (%)
                "Kappa_R1",  # 右前轮纵向滑移率 (%)
                "Kappa_L2",  # 左后轮纵向滑移率 (%)
                "Kappa_R2",  # 右后轮纵向滑移率 (%)
            ]
            self.export_label_array = base_export_labels + privileged_tire_force_labels
            return

        logger.error(f"Unsupported NormalVehicle mode: {self.mode}")
        raise ValueError(f"Unsupported NormalVehicle mode: {self.mode}")

    def get_import_labels(self):
        """ getter of import value labels """
        return self.import_label_array.copy()

    def get_export_labels(self):
        """ getter of export value labels """
        return self.export_label_array.copy()

    def echo_command_for_carsim_gui(self):
        """ input those commands into 'Additional Data' in the carsim gui. """
        logger.warn("Do not forget to set following variables on carsim gui.")

        # generate command for carsim gui
        _cmd = os.linesep

        # add commands for import variables
        for imp in self.import_label_array:
            _cmd += "IMPORT " + imp + " Replace 0.0! 1" + os.linesep

        # add commands for export variables
        for exp in self.export_label_array:
            _cmd += "EXPORT " + exp + " Replace 0.0! 1" + os.linesep

        panel = Panel(Text(_cmd))
        print(panel)
