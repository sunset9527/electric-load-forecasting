# -*- coding: utf-8 -*-
"""
日志工具模块
提供统一的日志记录功能，支持文件输出和日志级别控制
"""
import logging
import os
import datetime


class Logger(object):
    """
    日志记录器封装类

    提供带时间戳的日志文件记录功能，支持多种日志级别

    Attributes:
    -----------
    logger : logging.Logger
        标准库日志记录器实例

    Example:
    --------
    >>> logger = Logger('../', 'train').get_logger()
    >>> logger.info("训练开始")
    >>> logger.error("发生错误")
    """

    # 日志级别关系映射
    level_relations = {
        'debug': logging.DEBUG,
        'info': logging.INFO,
        'warning': logging.WARNING,
        'error': logging.ERROR,
        'critical': logging.CRITICAL
    }

    def __init__(self, root_path, log_name, level='info',
                 fmt='%(asctime)s - %(levelname)s: %(message)s'):
        """
        初始化日志记录器

        Parameters:
        -----------
        root_path : str
            日志文件保存的根目录
        log_name : str
            日志文件名（不含扩展名）
        level : str, optional
            日志级别，默认为'info'
        fmt : str, optional
            日志格式字符串
        """
        self.root_path = root_path
        self.log_name = log_name
        self.fmt = fmt

        # 创建Logger实例
        self.logger = logging.getLogger(log_name)
        self.logger.setLevel(self.level_relations.get(level))

    def get_logger(self):
        """
        获取配置好的日志记录器

        Returns:
        --------
        logging.Logger
            配置完成的标准库日志记录器

        Notes:
        ------
        日志文件保存在 {root_path}/log/{log_name}.log
        """
        # 创建日志目录
        path = os.path.join(self.root_path, 'log')
        os.makedirs(path, exist_ok=True)

        # 日志文件路径
        file_name = os.path.join(path, self.log_name + '.log')

        # 创建文件处理器
        file_handler = logging.FileHandler(
            file_name, encoding="utf-8", mode="a"
        )

        # 设置日志格式
        formatter = logging.Formatter(self.fmt)
        file_handler.setFormatter(formatter)

        # 添加处理器到Logger
        self.logger.addHandler(file_handler)

        return self.logger


if __name__ == '__main__':
    # 演示日志功能
    # 1. 创建日志对象
    logger = Logger('../', 'test').get_logger()

    # 2. 写入不同级别的日志
    logger.debug("这是调试信息")
    logger.info("这是普通信息")
    logger.warning("这是警告信息")
    logger.error("这是错误信息")

    # 3. 带异常信息的日志
    try:
        result = 10 / 0
    except Exception as e:
        logger.error(f"计算出错: {e}")
