# 替代qlib.utils模块的简单实现


def fname_to_code(filename):
    """
    从文件名提取股票代码
    例如："000001.SH" -> "000001.SH"
    """
    # 假设文件名就是股票代码格式，直接返回
    return filename


def code_to_fname(code):
    """
    将股票代码转换为文件名格式
    例如："000001.SH" -> "000001.SH"
    """
    # 假设股票代码已经是文件名格式，直接返回
    return code