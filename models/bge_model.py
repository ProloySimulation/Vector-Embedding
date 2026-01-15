from typing import Optional
from fastapi import logger
import torch
from transformers import AutoModel, AutoTokenizer


class BGEModel:
    def __init__(self, model_path: str, device: str = "cuda"):
        self.model_path = model_path
        self.device = torch.device(device)
        self._model: Optional[AutoModel] = None
        self._tokenizer: Optional[AutoTokenizer] = None
        self.is_loaded = False
    
    def load(self) -> None:
        """Load model and tokenizer."""
        # logger.info(f"Loading BGE-M3 model from {self.model_path}")
        
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self._model = AutoModel.from_pretrained(self.model_path)
        self._model.eval()
        self._model.to(self.device)
        
        self.is_loaded = True
        # logger.info(f"BGE-M3 model loaded on {self.device}")
    
    @staticmethod
    def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Apply mean pooling to get sentence embedding."""
        input_mask_expanded = (
            attention_mask.unsqueeze(-1)
            .expand(last_hidden_state.size())
            .float()
        )
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask
    
    def encode(self, text: str, max_length: int = 512) -> np.ndarray:
        
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        
        # Tokenize
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate embedding
        with torch.no_grad():
            outputs = self._model(**inputs)
            sentence_embedding = self.mean_pool(
                outputs.last_hidden_state,
                inputs['attention_mask']
            )
            # Normalize
            sentence_embedding = torch.nn.functional.normalize(
                sentence_embedding,
                p=2,
                dim=1
            )
        
        return sentence_embedding.cpu().numpy().flatten()
    
    def unload(self) -> None:
        """Unload model from memory."""
        self._model = None
        self._tokenizer = None
        self.is_loaded = False
        # logger.info("BGE-M3 model unloaded")