""" setting up a logger for the multi-agent package """
from logging import basicConfig, DEBUG, INFO, WARNING, ERROR, CRITICAL, Logger, getLogger, FileHandler, Formatter
from rich.logging import RichHandler
import time
import logging

"""Note : Print Levels
1. CRITICAL
2. ERROR
3. WARNING
4. INFO
5. DEBUG
"""


def initialize_logging(name: str = None) -> logging.Logger:
    """Initialize logger for logging system（日志器名称为时间格式）.

    Args:
        name (str, optional): 自定义日志器名称，若为None则使用时间作为名称.
            - Defaults to None.

    Returns:
        logging.Logger: 配置好的日志器
    """
    # 1. 生成时间格式的日志器名称（核心修改：时间作为logger name）
    if name is None:
        # 时间格式：年-月-日_时-分-秒-微秒（确保唯一性，避免重复）
        time_str = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
        # 可选：添加微秒，进一步保证名称唯一
        # time_str = f"{time_str}_{int(time.time() * 1000) % 1000}"
        logger_name = f"Logger_{time_str}"
    else:
        logger_name = name

    # 2. logger 配置（可选：在输出格式中包含日志器名称（即时间名称））
    # 格式说明：%(asctime)s（日志记录时间） - %(name)s（日志器名称=时间） - %(message)s（日志内容）
    FORMAT = "%(asctime)s - %(name)s - %(message)s"
    DATE_FORMAT = "%m/%d,%H:%M:%S"  # 日志记录时间的格式
    basicConfig(
        level=ERROR,
        format=FORMAT,
        datefmt=DATE_FORMAT,
        handlers=[RichHandler(rich_tracebacks=True)],
    )

    # 3. 获取指定时间名称的logger
    logger = getLogger(logger_name)

    return logger
