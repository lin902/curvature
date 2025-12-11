import os
import time
import matplotlib.pyplot as plt
import numpy as np

class Visualization:
    def __init__(self, save_dir="./curvature_results"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
    
    def plot_histogram(self, curvatures, model_name, dataset_name, embedding_type, bins=60):
        """绘制ORC分布直方图"""
        plt.figure(figsize=(8, 6))
        plt.hist(curvatures, bins=bins, density=True, alpha=0.8, color="#377eb8")
        plt.xlabel("Ollivier–Ricci curvature κ(i,j)")
        plt.ylabel("Density")
        plt.title(f"ORC Distribution - {model_name} ({embedding_type}) on {dataset_name}")
        
        # 添加统计信息
        mean_kappa = np.nanmean(curvatures)
        median_kappa = np.nanmedian(curvatures)
        plt.axvline(mean_kappa, color='red', linestyle='--', label=f'Mean: {mean_kappa:.4f}')
        plt.axvline(median_kappa, color='green', linestyle='--', label=f'Median: {median_kappa:.4f}')
        plt.legend()
        
        plt.tight_layout()
        
        # 保存图像
        timestamp = time.strftime("_%Y%m%d_%H%M%S")
        filename = f"orc_histogram_{model_name.replace('/', '_')}_{embedding_type}_{dataset_name}{timestamp}.png"
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        print(f"直方图已保存至: {save_path}")
        plt.close()
    
    def plot_comparison(self, orc_results, embedding_type, bins=60):
        """绘制不同模型/数据集的ORC分布对比图"""
        plt.figure(figsize=(10, 8))
        
        colors = ['#377eb8', '#e41a1c', '#4daf4a', '#984ea3', '#ff7f00', '#ffff33', '#a65628']
        
        for i, (model_name, dataset_name, curvatures) in enumerate(orc_results):
            color = colors[i % len(colors)]
            plt.hist(curvatures, bins=bins, density=True, alpha=0.6, color=color, label=f"{model_name} on {dataset_name}")
        
        plt.xlabel("Ollivier–Ricci curvature κ(i,j)")
        plt.ylabel("Density")
        plt.title(f"ORC Distribution Comparison ({embedding_type})")
        plt.legend()
        plt.tight_layout()
        
        # 保存图像
        timestamp = time.strftime("_%Y%m%d_%H%M%S")
        filename = f"orc_comparison_{embedding_type}{timestamp}.png"
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        print(f"对比图已保存至: {save_path}")
        plt.close()
    
    def save_statistics(self, orc_results, embedding_type):
        """保存ORC统计信息到文件"""
        stats = []
        
        for model_name, dataset_name, curvatures in orc_results:
            mean_kappa = np.nanmean(curvatures)
            median_kappa = np.nanmedian(curvatures)
            std_kappa = np.nanstd(curvatures)
            min_kappa = np.nanmin(curvatures)
            max_kappa = np.nanmax(curvatures)
            
            stats.append({
                "model": model_name,
                "dataset": dataset_name,
                "embedding_type": embedding_type,
                "mean": mean_kappa,
                "median": median_kappa,
                "std": std_kappa,
                "min": min_kappa,
                "max": max_kappa,
                "count": len(curvatures)
            })
        
        # 保存到CSV文件
        timestamp = time.strftime("_%Y%m%d_%H%M%S")
        filename = f"orc_statistics_{embedding_type}{timestamp}.csv"
        save_path = os.path.join(self.save_dir, filename)
        
        with open(save_path, "w") as f:
            # 写入表头
            f.write("model,dataset,embedding_type,mean,median,std,min,max,count\n")
            
            # 写入数据
            for stat in stats:
                f.write(f"{stat['model']},{stat['dataset']},{stat['embedding_type']},{stat['mean']},{stat['median']},{stat['std']},{stat['min']},{stat['max']},{stat['count']}\n")
        
        print(f"统计信息已保存至: {save_path}")