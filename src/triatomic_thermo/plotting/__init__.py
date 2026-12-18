# -*- coding: utf-8 -*-
"""
绘图层入口。

按图的功能拆成 7 个模块，每个模块只负责一类图：
    plot_dataset            数据总览、划分示意、光谱–目标相关性
    plot_parity             预测 vs 实际、残差分布
    plot_temperature_curve  热力学量–温度曲线、误差的温度结构
    plot_distribution       样本–目标值分布
    plot_feature_importance 描述符贡献（置换重要性）
    plot_descriptor_weight  描述符权重占比（每目标 Top-K 柱状图）
    plot_model_comparison   模型横向对比、协议对照、稳定性

命名约定：``figNN_<语义>_<对象>.png``，NN 是该文件夹内的序号，
        同一目标文件夹下按序号即可排出叙述顺序。
"""
from __future__ import annotations

from . import (plot_ablation, plot_baselines, plot_dataset,
               plot_descriptor_weight, plot_diagnostics,
               plot_distribution, plot_feature_importance,
               plot_model_comparison, plot_parity, plot_shap,
               plot_temperature_curve, plot_uq)
from .plot_style import (current_root, protocol, protocol_name, save,
                         set_output, setup, use_output)

__all__ = ["setup", "save", "set_output", "use_output", "current_root",
           "protocol", "protocol_name", "plot_dataset", "plot_parity",
           "plot_temperature_curve", "plot_distribution",
           "plot_feature_importance", "plot_descriptor_weight",
           "plot_model_comparison", "plot_shap", "plot_diagnostics",
           "plot_uq", "plot_baselines", "plot_ablation"]
