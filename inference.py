
import torch
import numpy as np
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
from util import print_time_cost

def extract_embeddings_and_predict(model, tokenizer, test_data):
    """
    提取 embedding/last_hidden_state + 生成答案 + 计算准确率
    Args:
        model: Qwen2.5-1.5B 模型实例
        tokenizer: Qwen2.5 tokenizer 实例
        test_data: 预处理后的 GSM8K test 集
        device: 运行设备（cuda/cpu）
    Returns:
        results: 列表，包含每个样本的 embedding/last_hidden_state/预测结果
        accuracy: 整体准确率
    """
    model.eval()
    results = []
    correct = 0
    total = len(test_data)
    model_device = next(model.parameters()).device

    for idx, sample in enumerate(test_data):
        if idx % 10 == 0:
            print(f"处理第 {idx}/{total} 条样本")
        
        # 1. 准备输入
        input_ids = sample["input_ids"].unsqueeze(0).to(model_device)  # [1, max_seq_len]
        attention_mask = sample["attention_mask"].unsqueeze(0).to(model_device)  # [1, max_seq_len]
        
        # 提取原始 Input Embedding（未经 Transformer 编码）
        embedding_layer = model.get_input_embeddings()
        inputs_embeds = embedding_layer(input_ids)  # [1, max_seq_len, dim]
        token_emb = inputs_embeds.squeeze(0)            # [seq_len, dim]
        mask = attention_mask.squeeze(0).to(torch.bool) # [seq_len]
        valid_token_emb = token_emb[mask] 
        raw_embedding =  valid_token_emb  # [valid_seq_len, dim]

        start = time.perf_counter()
        # 2. 前向传播（提取 embedding/last_hidden_state）
        with torch.no_grad():
            
            # 提取 Last Hidden State（经 Transformer 编码）
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            last_hidden_state = outputs.hidden_states[-1]
            print(f"Last Hidden State shape: {last_hidden_state.shape}")
        start = print_time_cost(start, "get hidden states")

        generate_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=100,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
        start = print_time_cost(start, "generate text")
        # 解码生成结果（去除输入部分）
        generate_text = tokenizer.decode(
            generate_ids[0],
            skip_special_tokens=True
        ).strip()
        print(f"生成文本：{generate_text}")
        # 4. 解析预测答案（提取数字）
        numbers = re.findall(r"\d+\.?\d*", generate_text)
        # 添加安全检查
        if numbers:
            pred_answer = numbers[-1]  # 取最后一个数字
        else:
            pred_answer = ""
            print(f"样本 {idx} 未生成数字，原文本：{generate_text}")
        ground_truth = sample["ground_truth"]
        
        # 5. 统计准确率
        if pred_answer == ground_truth:
            correct += 1
        
        # 6. 保存结果（转 numpy 便于存储）
        results.append({
            "question_idx": idx,
            "question": sample["question"],
            "ground_truth": ground_truth,
            "pred_text": generate_text,
            "pred_answer": pred_answer,
            "raw_embedding": raw_embedding.cpu().numpy(),  # [1, max_seq_len, hidden_dim]
            "last_hidden_state": torch.stack(last_hidden_states_list, dim=1).cpu().numpy()  # [1, num_tokens, hidden_dim]
        })
    
    # 计算整体准确率
    accuracy = correct / total * 100
    print(f"\n推理完成！总样本数：{total}，正确数：{correct}，准确率：{accuracy:.2f}%")
    return results, accuracy

# 测试推理（可选）
if __name__ == "__main__":
    # 加载模型和 tokenizer
    start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "Qwen/Qwen2.5-1.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16,
        device_map="auto"
    )
    start = print_time_cost(start, "load model")
    # 加载测试数据
    from data_loader import load_gsm8k_test
    test_data = load_gsm8k_test(tokenizer)
    start = print_time_cost(start, "load data")
    # 推理
    example =test_data[:2]
    print(f"测试推理：{example[0]['question']}")
    results, accuracy = extract_embeddings_and_predict(model, tokenizer, example)
    print(f"最终准确率：{accuracy:.2f}%")