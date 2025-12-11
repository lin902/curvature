import json
import os
from datasets import load_dataset
from transformers import AutoTokenizer

def load_gsm8k_test(tokenizer, max_seq_len=512):
    """
    加载 GSM8K test 集并预处理
    Args:
        tokenizer: Qwen2.5 tokenizer 实例
        max_seq_len: 最大序列长度
    Returns:
        test_data: 列表，每个元素包含 {question, answer, input_ids, attention_mask}
    """
    # 加载 GSM8K 数据集（test 集）
    dataset = load_dataset("gsm8k", "main", split="test")
    
    # 预处理函数：清洗问题/答案，构造模型输入
    def preprocess_example(example):
        # 清洗问题（去除多余空格）
        question = example["question"].strip()
        # 提取标准答案（GSM8K 答案格式："#### 42" → 提取 42）
        answer_str = example["answer"].split("####")[-1].strip()
        # 构造模型输入提示（CoT 格式，引导模型生成数字答案）
        prompt = f"Answer the following math problem and output the answer (only the number):\n{question}\nAnswer:"
        
        # Tokenize 输入
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_seq_len
        )
        return {
            "question": question,
            "prompt": prompt,
            "ground_truth": answer_str,
            "input_ids": inputs["input_ids"].squeeze(0),  # [max_seq_len]
            "attention_mask": inputs["attention_mask"].squeeze(0)  # [max_seq_len]
        }
    
    # 批量预处理
    test_data = [preprocess_example(example) for example in dataset]
    print(f"load GSM8K test set, total {len(test_data)} samples")
    return test_data

# 测试数据加载
if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    test_data = load_gsm8k_test(tokenizer)
    print(f"gsm8k test set example:{test_data[0]}")
    print(f"example:\nquestion:{test_data[0]['question']}\nground_truth:{test_data[0]['ground_truth']}")
