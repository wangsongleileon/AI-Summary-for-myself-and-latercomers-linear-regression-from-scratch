# 线性回归：从零实现（NumPy）

一个**可复用、可调试、可视化**的线性回归模型，纯 NumPy 实现，无 sklearn 依赖。

## ✨ 特性
- 支持多特征输入
- 自动输入校验与 reshape
- 训练过程日志（`verbose=True`）
- 内置损失曲线绘制
- 预测值 vs 真实值对比图
- 兼容 sklearn API（`fit`, `predict`, `score`）

## 快速开始

### 安装依赖
```bash
pip install -r requirements.txt