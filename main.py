import os
import argparse
import numpy as np
from src.data_handler import DataHandler
from src.model_inference import ModelInference
from src.orc_calculator import ORCCalculator
from src.visualization import Visualization

def main():
    parser = argparse.ArgumentParser(description="Ollivier-Ricci Curvature Analysis for Language Models")
    parser.add_argument("--model_names", nargs="+", required=True, help="模型名称列表（如：Qwen/Qwen2.5-1.5B deepseek-ai/deepseek-llm-7b-base）")
    parser.add_argument("--dataset_names", nargs="+", required=True, help="数据集名称列表（如：gsm8k mmlu）")
    parser.add_argument("--embedding_types", nargs="+", default=["input", "last_hidden"], help="嵌入类型列表（input 或 last_hidden）")
    parser.add_argument("--k", type=int, default=5, help="k-NN参数")
    parser.add_argument("--metric", default="cosine", help="距离度量（cosine 或 euclidean）")
    parser.add_argument("--max_nodes", type=int, default=5000, help="图的最大节点数")
    parser.add_argument("--max_samples", type=int, default=1000, help="每个数据集使用的最大样本数")
    parser.add_argument("--max_edges", type=int, default=2000, help="计算ORC的最大边数")
    parser.add_argument("--save_dir", default="./curvature_results", help="结果保存目录")
    
    args = parser.parse_args()
    
    # 初始化组件
    data_handler = DataHandler()
    viz = Visualization(save_dir=args.save_dir)
    
    # 遍历所有模型、数据集和嵌入类型
    for model_name in args.model_names:
        print(f"\n=== 处理模型: {model_name} ===")
        
        # 初始化模型
        model_inference = ModelInference(model_name)
        
        for dataset_name in args.dataset_names:
            print(f"\n--- 处理数据集: {dataset_name} ---")
            
            # 加载数据集
            dataset = data_handler.load_dataset(dataset_name)
            
            # 提取文本
            texts = data_handler.extract_texts(dataset, max_samples=args.max_samples)
            print(f"提取了 {len(texts)} 个文本样本")
            
            for embedding_type in args.embedding_types:
                print(f"\n+++ 处理嵌入类型: {embedding_type} +++")
                
                # 获取嵌入向量
                embeddings = model_inference.get_embeddings(texts, embedding_type=embedding_type)
                print(f"获取了 {embeddings.shape[0]} 个嵌入向量，维度: {embeddings.shape[1]}")
                
                # 计算ORC
                orc_calculator = ORCCalculator(
                    k=args.k,
                    metric=args.metric,
                    max_nodes=args.max_nodes
                )
                
                # 构建图
                orc_calculator.build_graph(embeddings)
                print(f"构建了图: {orc_calculator.graph.number_of_nodes()} 个节点, {orc_calculator.graph.number_of_edges()} 条边")
                
                # 计算ORC
                curvatures = orc_calculator.compute_orc(max_edges=args.max_edges)
                print(f"计算了 {curvatures.shape[0]} 条边的ORC")
                print(f"ORC统计 - 均值: {np.nanmean(curvatures):.4f}, 中位数: {np.nanmedian(curvatures):.4f}")
                
                # 可视化
                viz.plot_histogram(curvatures, model_name, dataset_name, embedding_type)
    
    print("\n=== 分析完成！===")

if __name__ == "__main__":
    main()