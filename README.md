# Ollivier-Ricci Curvature (ORC) 分析项目

该项目用于计算和分析不同语言模型在不同数据集上的嵌入空间的Ollivier-Ricci Curvature (ORC)分布。

## 项目结构

```
curvature/
├── src/                  # 源代码目录
│   ├── data_handler.py   # 数据处理模块
│   ├── model_inference.py # 模型推理模块
│   ├── orc_calculator.py # ORC计算模块
│   └── visualization.py  # 可视化模块
├── data/                 # 数据集目录（自动创建）
├── curvature_results/    # 结果保存目录（自动创建）
├── main.py               # 主程序入口
├── requirements.txt      # 项目依赖
└── README.md             # 项目说明
```

## 依赖安装

```bash
pip install -r requirements.txt
```

## 使用方法

运行主程序`main.py`，指定要分析的模型、数据集和嵌入类型：

```bash
python main.py --model_names Qwen/Qwen2.5-1.5B deepseek-ai/deepseek-llm-7b-base meta-llama/Llama-2-7b-hf --dataset_names gsm8k mmlu strategyqa --embedding_types input last_hidden
```

### 参数说明

- `--model_names`: 要分析的模型名称列表（来自HuggingFace Hub）
- `--dataset_names`: 要分析的数据集名称列表
- `--embedding_types`: 嵌入类型列表（input：输入嵌入，last_hidden：最后一层隐藏状态嵌入）
- `--k`: k-NN图的k值（默认：5）
- `--metric`: 距离度量（cosine或euclidean，默认：cosine）
- `--max_nodes`: 图的最大节点数（默认：5000）
- `--max_samples`: 每个数据集使用的最大样本数（默认：1000）
- `--max_edges`: 计算ORC的最大边数（默认：2000）
- `--save_dir`: 结果保存目录（默认：./curvature_results）

## 支持的模型

- DeepSeek系列（如：deepseek-ai/deepseek-llm-7b-base）
- Qwen2.5/3系列（如：Qwen/Qwen2.5-1.5B, Qwen/Qwen3-7B）
- LLaMA2/3系列（如：meta-llama/Llama-2-7b-hf, meta-llama/Llama-3-8B）

## 支持的数据集

- GSM8K：数学问题解决数据集
- AIME2025：美国数学邀请赛2025年题目
- MATH500：500道数学竞赛题
- MMLU：大规模多任务语言理解
- StrategyQA：策略问答数据集
- LiveCode：编程问题数据集
- BenchHi-ToM：心智理论基准测试

## 结果说明

程序运行后，将在`curvature_results`目录下生成：

1. **直方图**：每个模型-数据集-嵌入类型组合的ORC分布直方图
2. **统计信息**：包含ORC均值、中位数、标准差等统计数据的CSV文件

## 注意事项

1. 计算ORC是一个计算密集型任务，特别是对于大型模型和数据集
2. 建议先使用较小的`max_nodes`和`max_edges`参数进行测试
3. 部分数据集可能需要额外的权限或配置才能访问

## 参考

- Ollivier-Ricci Curvature计算方法参考自`example.py`
- 嵌入提取基于HuggingFace Transformers库
- 图构建和最短路径计算使用NetworkX库