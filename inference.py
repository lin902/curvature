import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

def extract_embeddings_and_predict(model, tokenizer, test_data, device="cuda"):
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

    for idx, sample in enumerate(test_data):
        if idx % 10 == 0:
            print(f"🔍 处理第 {idx}/{total} 条样本")
        
        # 1. 准备输入
        input_ids = sample["input_ids"].unsqueeze(0).to(device)  # [1, max_seq_len]
        attention_mask = sample["attention_mask"].unsqueeze(0).to(device)  # [1, max_seq_len]
        
        # 2. 前向传播（提取 embedding/last_hidden_state）
        with torch.no_grad():
            # 提取原始 Input Embedding（未经 Transformer 编码）
            embedding_layer = model.get_input_embeddings()
            raw_embedding = embedding_layer(input_ids)  # [1, max_seq_len, hidden_dim]
            
            # 提取 Last Hidden State（经 Transformer 编码）
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True  # 启用隐藏层输出
            )
            last_hidden_state = outputs.last_hidden_state  # [1, max_seq_len, hidden_dim]
        
        # 3. 生成答案（贪心解码，适合小模型）
        generate_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=100,  # 生成答案的最大长度
            do_sample=False,  # 贪心解码（无随机性）
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
        # 解码生成结果（去除输入部分）
        generate_text = tokenizer.decode(
            generate_ids[0][len(input_ids[0]):],
            skip_special_tokens=True
        ).strip()
        
        # 4. 解析预测答案（提取数字）
        pred_answer = extract_number_from_text(generate_text)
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
            "last_hidden_state": last_hidden_state.cpu().numpy()  # [1, max_seq_len, hidden_dim]
        })
    
    # 计算整体准确率
    accuracy = correct / total * 100
    print(f"\n📊 推理完成！总样本数：{total}，正确数：{correct}，准确率：{accuracy:.2f}%")
    return results, accuracy

def extract_number_from_text(text):
    """
    从生成文本中提取数字答案（适配 GSM8K 格式）
    Args:
        text: 模型生成的文本
    Returns:
        str: 提取的数字（空字符串表示未提取到）
    """
    # 提取所有数字（包含整数/小数）
    import re
    numbers = re.findall(r"\d+\.?\d*", text)
    # 取最后一个数字（GSM8K 答案通常在最后）
    return numbers[-1] if numbers else ""

# 测试推理（可选）
if __name__ == "__main__":
    # 加载模型和 tokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "Qwen/Qwen2.5-1.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    ).to(device)
    
    # 加载测试数据
    from data_loader import load_gsm8k_test
    test_data = load_gsm8k_test(tokenizer)
    
    # 推理
    results, accuracy = extract_embeddings_and_predict(model, tokenizer, test_data, device)
    print(f"最终准确率：{accuracy:.2f}%")