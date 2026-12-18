# -*- coding: utf-8 -*-
"""
三原子分子热力学性质的机器学习工程。

模块地图
--------
    config              路径、物理常数、目标/特征/模型定义（唯一真源）
    data_loader         读取 → 体检 → 清洗 → 解析特征
    statistical_thermo  谐振子–刚性转子配分函数（物理先验 + 参考线）
    feature_builder     特征矩阵组装与标准化
    data_splitter       随机划分（插值）/ 分组划分（外推）/ 温区留出
    model_zoo           五个回归模型工厂
    pruning             逐目标剔弱的唯一策略（训练/绘图/报告共用）
    evaluator           R²/RMSE/MAE/偏差/最大误差
    residual            残差学习包装器与 L0 / skill score
    trainer             训练主循环、重复划分、模型落盘
    interpreter         置换重要性
    plotting            六类图，见 plotting/__init__.py
    report              自动生成 outputs/report.md
"""
from . import config  # noqa: F401

__version__ = "1.0.0"
__all__ = ["config"]
