import logging
import os

def log_message(msg):
    # 创建一个logger对象
    logger = logging.getLogger(__name__)
    # 设置日志级别为DEBUG
    logger.setLevel(logging.DEBUG)
    # 创建一个文件处理器，将日志写入log.txt文件中
    log_file = os.path.join(os.getcwd(), "log.txt")
    handler = logging.FileHandler(log_file)
    # 设置日志格式
    formatter = logging.Formatter('[%(asctime)s] %(message)s')
    formatter.datefmt = '%Y-%m-%d %H:%M:%S'
    handler.setFormatter(formatter)
    # 添加处理器到logger对象
    logger.addHandler(handler)
    # 格式化日志信息
    log_msg = f"{msg}"
    # 写入日志信息
    logger.debug(log_msg)
    # 关闭文件处理器
    handler.close()
    # 从logger对象中移除处理器
    logger.removeHandler(handler)