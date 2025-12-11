import os
import torch
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from data_loader import load_gsm8k_test
from inference import extract_embeddings_and_predict

def main():
    # 1. 配置参数
    MODEL_NAME = "Qwen/Qwen2.5-1.5B"
    MAX_SEQ_LEN = 512
    SAVE_DIR = "./qwen2.5_gsm8k_results"
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    # 2. 设备配置
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"💻 使用设备：{device}")
    
    # 3. 加载 Tokenizer 和 Model
    print(f"📥 加载模型：{MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True
    )
    # 设置 padding token（Qwen2.5 默认无，需手动指定）
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,  # 半精度节省显存
        device_map="auto",
        trust_remote_code=True
    ).to(device)
    
    # 4. 加载 GSM8K 测试集
    test_data = load_gsm8k_test(tokenizer, max_seq_len=MAX_SEQ_LEN)
    
    # 5. 模型推理（提取 embedding/last_hidden_state + 计算准确率）
    results, accuracy = extract_embeddings_and_predict(
        model=model,
        tokenizer=tokenizer,
        test_data=test_data,
        device=device
    )
    
    # 6. 保存结果
    # 6.1 保存元数据（准确率、配置）
    meta_info = {
        "model_name": MODEL_NAME,
        "dataset": "GSM8K test",
        "sample_count": len(test_data),
        "accuracy": f"{accuracy:.2f}%",
        "max_seq_len": MAX_SEQ_LEN,
        "device": device
    }
    with open(os.path.join(SAVE_DIR, "meta_info.json"), "w", encoding="utf-8") as f:
        json.dump(meta_info, f, ensure_ascii=False, indent=4)
    
    # 6.2 保存推理结果（仅保存文本信息，embedding 单独存为 npy）
    text_results = []
    embedding_list = []
    hidden_state_list = []
    for res in results:
        text_results.append({
            "question_idx": res["question_idx"],
            "question": res["question"],
            "ground_truth": res["ground_truth"],
            "pred_text": res["pred_text"],
            "pred_answer": res["pred_answer"]
        })
        embedding_list.append(res["raw_embedding"])
        hidden_state_list.append(res["last_hidden_state"])
    
    # 保存文本结果
    with open(os.path.join(SAVE_DIR, "inference_results.json"), "w", encoding="utf-8") as f:
        json.dump(text_results, f, ensure_ascii=False, indent=4)
    
    # 保存 embedding/last_hidden_state（numpy 格式，便于后续分析）
    np.save(os.path.join(SAVE_DIR, "raw_embeddings.npy"), np.concatenate(embedding_list, axis=0))
    np.save(os.path.join(SAVE_DIR, "last_hidden_states.npy"), np.concatenate(hidden_state_list, axis=0))
    
    print(f"\n✅ 所有结果已保存至：{SAVE_DIR}")
    print(f"📈 最终准确率：{accuracy:.2f}%")

if __name__ == "__main__":
    main()