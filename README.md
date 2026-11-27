# Project 2 · 鸢尾花分类器可视化

深圳大学 Python 程序设计实验。使用 Iris 数据集比较逻辑回归和随机森林的二维预测，再用二分类逻辑回归展示三维决策平面和类别概率。扩展任务回放训练时保存的 301 组参数。

## 复现

在仓库根目录运行以下命令。推荐 Python 3.10 或更新版本，Iris 数据随 scikit-learn 提供。

```bash
python -m pip install -r requirements.txt
python main.py --completed
```

默认生成到 `outputs/`。最后一行 `Unfinished plotting calls: 0` 表示四个基础绘图函数均已运行。固定分层划分种子为 42，本次验证准确率为逻辑回归 91.11%、随机森林 95.56%。

## 文件说明

| 路径 | 用途 |
|---|---|
| `main.py` | 拟合模型、评估和导出图形 |
| `tasks.py` | TODO A–D 绘图与训练回放帧 |
| `data/learning_states.npz` | 第 0–300 轮的权重与偏置 |
| `data/learning_history.csv` | 对应轮次的训练集与验证集准确率 |
| `outputs/` | 六张基础图、原始训练回放 GIF 和报告使用的首尾帧对比 |
| `report.tex` | 深圳大学模板实验报告 |

## 编译报告

用 Overleaf 导入 `report.tex` 和 `outputs/`，主文档选 `report.tex`，编译器选 XeLaTeX。也可在仓库根目录运行两次 `xelatex report.tex`。

版式源自 [深圳大学实验报告模板](https://github.com/ChaoFan996/Experiment-Report-Template-SZU)。
