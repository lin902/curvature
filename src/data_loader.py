# src/data_processing/dataset_loader.py
import os
import json
import re
import random
from pathlib import Path
from typing import List, Dict, Optional, Union, Tuple
import requests
from datasets import load_dataset
from tqdm import tqdm

class DatasetLoader:
    """统一的数据集加载接口 - 支持几何分析和性能评估"""
    
    def __init__(self, data_dir: str = "./data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # 数据集配置
        self.dataset_configs = {
            'GSM8K': {
                'source': 'huggingface',
                'hf_name': 'openai/gsm8k',
                'subset': 'main',
                'task_type': 'math_cot',  # chain-of-thought math
                'fields': {
                    'question': 'question',
                    'answer': 'answer',
                    'label_extractor': self._extract_gsm8k_answer
                },
                'metric': 'exact_match'
            },
            'AIME2025': {
                'source': 'huggingface',
                'hf_name': 'opencompass/AIME2025',
                'task_type': 'math_short',
                'fields': {
                    'question': 'problem',
                    'answer': 'answer',
                    'label_extractor': self._extract_aime_answer
                },
                'metric': 'exact_match'
            },
            'MATH500': {
                'source': 'huggingface',
                'hf_name': 'lighteval/MATH',
                'subset': 'all',
                'sample': 500,
                'task_type': 'math_cot',
                'fields': {
                    'question': 'problem',
                    'answer': 'solution',
                    'label_extractor': self._extract_math_answer
                },
                'metric': 'exact_match'
            },
            'MMLU': {
                'source': 'huggingface',
                'hf_name': 'cais/mmlu',
                'subset': 'all',
                'task_type': 'multiple_choice',
                'fields': {
                    'question': 'question',
                    'choices': 'choices',
                    'answer': 'answer',  # 0-3的索引
                    'label_extractor': self._extract_index_answer
                },
                'metric': 'accuracy'
            },
            'StrategyQA': {
                'source': 'huggingface',
                'hf_name': 'ChilleD/StrategyQA',
                'task_type': 'bool_qa',
                'fields': {
                    'question': 'question',
                    'answer': 'answer',  # True/False
                    'label_extractor': self._extract_bool_answer
                },
                'metric': 'accuracy'
            },
            'LiveCodeBench': {
                'source': 'huggingface',
                'hf_name': 'livecodebench/code_generation_lite',
                'task_type': 'code_generation',
                'fields': {
                    'question': 'question_content',
                    'answer': 'starter_code',
                    'test_cases': 'public_test_cases',
                    'label_extractor': self._extract_code_answer
                },
                'metric': 'pass@k'
            },
            'Hi-ToM': {
                'source': 'github',
                'url': 'https://github.com/ying-hui-he/Hi-ToM_dataset',
                'task_type': 'multiple_choice',
                'fields': {
                    'question': 'question',
                    'choices': 'choices',
                    'answer': 'answer',
                    'label_extractor': self._extract_index_answer
                },
                'metric': 'accuracy'
            }
        }
    
    # ========== 核心加载方法 ==========
    
    def load(self, dataset_name: str, split: str = 'test', 
             cache: bool = True, for_evaluation: bool = True) -> List[Dict]:
        """
        加载数据集
        
        Args:
            dataset_name: 数据集名称
            split: 'train', 'test', 'all'
            cache: 是否使用缓存
            for_evaluation: 是否提取标签用于评估
        
        Returns:
            标准化的数据列表，每个样本包含：
            - id: 唯一标识
            - text: 完整输入文本
            - question: 问题
            - answer: 原始答案
            - label: 提取的标准答案（用于评估）
            - choices: 选项（多选题）
            - metadata: 其他信息
        """
        if dataset_name not in self.dataset_configs:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        # 检查缓存
        cache_path = self.data_dir / dataset_name / f"{split}.json"
        if cache and cache_path.exists():
            print(f"Loading {dataset_name} from cache: {cache_path}")
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        
        # 加载原始数据
        config = self.dataset_configs[dataset_name]
        try:
            if config['source'] == 'huggingface':
                raw_data = self._load_from_huggingface(dataset_name, split)
            elif config['source'] == 'github':
                raw_data = self._load_from_github(dataset_name)
            else:
                raise ValueError(f"Unknown source: {config['source']}")
            
            # 标准化格式
            standardized = self._standardize_format(raw_data, dataset_name, for_evaluation)
            
            # 保存缓存
            if cache:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, 'w', encoding='utf-8') as f:
                    json.dump(standardized, f, indent=2, ensure_ascii=False)
                print(f"Cached {len(standardized)} samples to: {cache_path}")
            
            return standardized
        except Exception as e:
            print(f"Error processing {dataset_name}: {e}")
            return []
    
    def _standardize_format(self, data: List[Dict], dataset_name: str, 
                           for_evaluation: bool) -> List[Dict]:
        """
        标准化数据格式
        
        标准格式:
        {
            'id': str,
            'text': str,           # 完整输入（用于提取embedding）
            'question': str,       # 问题
            'answer': str,         # 原始答案
            'label': Any,          # 标准化的标签（用于评估）
            'choices': List[str],  # 选项（多选题）
            'metadata': dict
        }
        """
        config = self.dataset_configs[dataset_name]
        fields = config['fields']
        
        standardized = []
        for idx, item in tqdm(enumerate(data), total=len(data), desc=f"Standardizing {dataset_name}"):
            # 提取问题
            question = item.get(fields['question'], '')
            
            # 提取选项（如果有）
            choices = None
            if 'choices' in fields:
                choices = item.get(fields['choices'], [])
            
            # 构建完整输入文本
            if choices:
                # 多选题格式
                choice_text = '\n'.join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
                text = f"{question}\n\n{choice_text}"
            else:
                text = question
            
            # 提取原始答案
            answer_field = fields['answer']
            answer = item.get(answer_field, '')
            
            # 提取标准化标签（用于评估）
            label = None
            if for_evaluation and 'label_extractor' in fields:
                try:
                    label_extractor = fields['label_extractor']
                    label = label_extractor(item)
                except Exception as e:
                    print(f"Warning: Failed to extract label for {dataset_name}_{idx}: {e}")
                    label = None
            
            # 构建标准化样本
            standard_item = {
                'id': f"{dataset_name}_{idx}",
                'text': text,
                'question': question,
                'answer': answer,
                'label': label,
                'choices': choices,
                'metadata': {
                    'dataset': dataset_name,
                    'task_type': config['task_type'],
                    'metric': config['metric'],
                    'index': idx,
                    'original': item  # 保留原始数据
                }
            }
            
            standardized.append(standard_item)
        
        return standardized
    
    # ========== 标签提取器 ==========
    
    def _extract_gsm8k_answer(self, item: Dict) -> str:
        """
        从GSM8K答案中提取最终数值
        例如: "#### 42" -> "42"
        """
        answer = item['answer']
        # GSM8K的答案格式: "推理过程\n#### 最终答案"
        match = re.search(r'####\s*(.+)', answer)
        if match:
            return match.group(1).strip()
        return answer.strip()
    
    def _extract_aime_answer(self, item: Dict) -> str:
        """
        AIME答案是整数 000-999
        """
        answer = str(item['answer'])
        # 确保是3位数格式
        return answer.zfill(3)
    
    def _extract_math_answer(self, item: Dict) -> str:
        """
        从MATH数据集提取boxed答案
        例如: "\\boxed{42}" -> "42"
        """
        solution = item['solution']
        # 查找 \\boxed{...} 中的内容
        match = re.search(r'\\boxed\{(.+?)\}', solution)
        if match:
            return match.group(1).strip()
        return solution.strip()
    
    def _extract_index_answer(self, item: Dict) -> int:
        """
        提取索引类型的答案（0-3的索引）
        """
        return int(item['answer'])
    
    def _extract_bool_answer(self, item: Dict) -> bool:
        """
        StrategyQA答案是布尔值
        """
        answer = item['answer']
        if isinstance(answer, bool):
            return answer
        # 处理字符串格式
        answer_str = str(answer).lower()
        if answer_str in ['true', 'yes', '1']:
            return True
        elif answer_str in ['false', 'no', '0']:
            return False
        else:
            raise ValueError(f"Cannot parse bool answer: {answer}")
    
    def _extract_code_answer(self, item: Dict) -> Dict:
        """
        LiveCodeBench的答案是测试用例
        """
        return {
            'test_cases': item.get('public_test_cases', []),
            'starter_code': item.get('starter_code', '')
        }
    
    # ========== HuggingFace加载 ==========
    
    def _load_from_huggingface(self, dataset_name: str, split: str) -> List[Dict]:
        """从HuggingFace加载"""
        config = self.dataset_configs[dataset_name]
        
        try:
            # 加载数据集
            if 'subset' in config and config['subset'] != 'all':
                dataset = load_dataset(config['hf_name'], config['subset'])
            else:
                dataset = load_dataset(config['hf_name'])
            
            # 处理split
            if split == 'all':
                data = []
                for s in dataset.keys():
                    data.extend(list(dataset[s]))
            elif split == 'test':
                # 优先使用test，否则用validation或train
                if 'test' in dataset:
                    data = list(dataset['test'])
                elif 'validation' in dataset:
                    data = list(dataset['validation'])
                else:
                    # 从train中采样作为测试集
                    train_data = list(dataset['train'])
                    data = train_data[:min(500, len(train_data))]
            else:
                data = list(dataset[split])
            
            # 采样（如果配置了sample）
            if 'sample' in config and config['sample'] < len(data):
                random.seed(42)
                data = random.sample(data, config['sample'])
            
            print(f"Loaded {len(data)} samples from {dataset_name}")
            return data
            
        except Exception as e:
            print(f"Error loading {dataset_name}: {e}")
            return []
    
    def _load_from_github(self, dataset_name: str) -> List[Dict]:
        """从GitHub加载"""
        if dataset_name == 'Hi-ToM':
            return self._load_hitom()
        else:
            raise NotImplementedError(f"GitHub loader for {dataset_name} not implemented")
    
    def _load_hitom(self) -> List[Dict]:
        """加载Hi-ToM"""
        local_path = self.data_dir / 'Hi-ToM' / 'hi-tom-test.json'
        
        if local_path.exists():
            with open(local_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        
        # 从GitHub下载
        github_url = "https://raw.githubusercontent.com/ying-hui-he/Hi-ToM_dataset/main/data/hi-tom-test.json"
        try:
            response = requests.get(github_url, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            local_path.parent.mkdir(parents=True, exist_ok=True)
            with open(local_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            return data
        except Exception as e:
            print(f"Error downloading Hi-ToM: {e}")
            return []
    
    # ========== 便捷方法 ==========
    
    def extract_texts(self, dataset_name: str, split: str = 'test', 
                     max_samples: Optional[int] = None) -> List[str]:
        """提取纯文本列表（用于embedding提取）"""
        data = self.load(dataset_name, split, for_evaluation=False)
        
        if max_samples:
            data = data[:max_samples]
        
        return [item['text'] for item in data]
    
    def get_labels(self, dataset_name: str, split: str = 'test') -> List:
        """提取标签列表（用于评估）"""
        data = self.load(dataset_name, split, for_evaluation=True)
        return [item['label'] for item in data if item['label'] is not None]