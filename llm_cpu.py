import os

GENERATORS = {
    "qwen-small": ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen", "Apache-2.0"),
    "qwen-base": ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen", "Apache-2.0"),
    "phi-mini": ("microsoft/Phi-4-mini-instruct", "Phi", "MIT"),
}
WEIGHTS = {
    GENERATORS["qwen-small"][0]: (
        "bartowski/Qwen2.5-0.5B-Instruct-GGUF", "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
        "41ba88dbac95fed2528c92514c131d73eb5a174b",
    ),
    GENERATORS["qwen-base"][0]: (
        "bartowski/Qwen2.5-1.5B-Instruct-GGUF", "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        "9eadc66189c7641e1ddd226b8267a9119b2ce2d4",
    ),
    GENERATORS["phi-mini"][0]: (
        "bartowski/microsoft_Phi-4-mini-instruct-GGUF", "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        "7ff82c2aaa4dde30121698a973765f39be5288c0",
    ),
}


class ChatModel:
    def __init__(self, path, device=None):
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama

        if device not in (None, "cpu"):
            raise ValueError("Эта версия рассчитана на CPU.")
        self.path = path
        repo, filename, self.revision = WEIGHTS[path]
        weights = hf_hub_download(repo, filename, revision=self.revision)
        self.model = Llama(model_path=weights, n_ctx=4096,
                           n_threads=int(os.environ.get("NLP_THREADS", min(4, os.cpu_count() or 1))), n_gpu_layers=0,
                           logits_all=False, seed=42, verbose=False)

    def generate(self, messages, max_new_tokens=850):
        answers = []
        for message in messages:
            completion = self.model.create_chat_completion(
                messages=[{"role": "user", "content": message}], temperature=0,
                max_tokens=min(480, max_new_tokens),
            )
            answers.append(completion["choices"][0]["message"]["content"] or "")
        return answers
