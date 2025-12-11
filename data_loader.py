import json
import os
from datasets import load_dataset
from transformers import AutoTokenizer

def load_gsm8k_test(tokenizer, max_seq_len=512):
    """
    加载 GSM8K test 集并预处理
    """
    # 加载数据集
    dataset = load_dataset("gsm8k", "main", split="test")
    
    # 设置 pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    def preprocess_example(example):
        question = example["question"].strip()
        answer_str = example["answer"].split("####")[-1].strip()
        prompt = f"Answer the following math problem and output the answer (only the number):\n{question}\nAnswer:"
        
        # Tokenize 输入 - 改用 left padding（对生成任务更友好）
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
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0)
        }
    
    test_data = [preprocess_example(example) for example in dataset]
    return test_data

# 测试数据加载
if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    sample = load_gsm8k_test(tokenizer)[0]
    print('Question:', sample['question'])
    print('Input IDs shape:', sample['input_ids'].shape)
    print('Ground truth:', sample['ground_truth'])
    print('Decoded input:')
    print(tokenizer.decode(sample['input_ids'], skip_special_tokens=False))
    print('\n--- 去除填充后 ---')
    # 只解码有效部分（attention_mask=1 的部分）
    valid_length = sample['attention_mask'].sum().item()
    print(tokenizer.decode(sample['input_ids'][:valid_length], skip_special_tokens=True))