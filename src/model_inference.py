import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel

class ModelInference:
    def __init__(self, model_name, device="cuda"):
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() else "cpu"
        
        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # 根据模型类型选择加载方式
        if "gpt" in model_name.lower() or "llama" in model_name.lower() or "qwen" in model_name.lower() or "deepseek" in model_name.lower():
            # 加载语言模型
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                low_cpu_mem_usage=True,
                device_map="auto",
                trust_remote_code=True
            )
        else:
            # 加载普通模型
            self.model = AutoModel.from_pretrained(
                model_name,
                low_cpu_mem_usage=True,
                device_map="auto",
                trust_remote_code=True
            )
    
    def get_embeddings(self, texts, embedding_type="input", max_length=512):
        """获取文本的嵌入向量"""
        if embedding_type == "input":
            return self._get_input_embeddings(texts)
        elif embedding_type == "last_hidden":
            return self._get_last_hidden_state_embeddings(texts, max_length)
        else:
            raise ValueError(f"Unknown embedding type: {embedding_type}")
    
    def _get_input_embeddings(self, texts):
        """获取输入嵌入（token embeddings）"""
        # 对文本分词，收集词ID
        token_ids = []
        for text in texts:
            ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            token_ids.extend(ids)
        
        # 去重
        unique_ids = list(sorted(set(token_ids)))
        
        # 获取嵌入矩阵
        emb_matrix = self._find_embedding_matrix()
        
        # 返回嵌入向量
        return emb_matrix[unique_ids].cpu().numpy()
    
    def _get_last_hidden_state_embeddings(self, texts, max_length=512):
        """获取最后一层隐藏状态的嵌入"""
        embeddings = []
        
        for text in texts:
            # 编码文本
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding="max_length"
            )
            
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # 前向传播，不计算梯度
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)
            
            # 获取最后一层隐藏状态
            last_hidden = outputs.hidden_states[-1]
            
            # 对每个token的隐藏状态取平均作为文本嵌入
            text_emb = last_hidden.mean(dim=1).cpu().numpy()
            embeddings.append(text_emb)
        
        return np.concatenate(embeddings, axis=0)
    
    def _find_embedding_matrix(self):
        """查找模型的嵌入矩阵"""
        # 常见名称优先
        for name in ["model.embed_tokens", "transformer.wte", "transformer.embed_tokens", "model.transformer.wte"]:
            mod = self.model
            ok = True
            for attr in name.split("."):
                if hasattr(mod, attr):
                    mod = getattr(mod, attr)
                else:
                    ok = False
                    break
            if ok and hasattr(mod, "weight"):
                return mod.weight.detach().cpu()
        
        # 兜底：遍历参数名中包含"embed"的模块
        for n, p in self.model.named_parameters():
            if "embed" in n and p.dim() == 2:
                return p.detach().cpu()
        
        raise RuntimeError("Could not locate embedding matrix")