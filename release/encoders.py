import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from threadpoolctl import threadpool_limits

# Репозиторий, ревизия, каталог весов, имя ONNX-файла.
SOURCES = {
    "ettin": ("Deckard618/textdet", "8b677e1bd3bc6421ae710352cda13ca65502147b",
              "ettin-68m", "model.onnx"),
    "ru": ("toiletsandpaper/russian-ai-text-detector-modernbert",
           "00141fe7ab18291ef0c4ab75bc00c0797e590a8b", "", "model_int8.onnx"),
    "xlm": ("mujian2026/multilingual-ai-text-detector",
            "60be618d23e169de6fe04b8e6135be7d8976abb7", "q8", "onnx/model_quantized.onnx"),
    "e5": ("Xenova/multilingual-e5-small", "761b726dd34fb83930e26aab4e9ac3899aa1fa78",
           "", "onnx/model_quantized.onnx"),
}


SOURCES["xlm_repr"] = SOURCES["xlm"]


def encoder_folder(root, name):
    return Path(root) / ("xlm" if name == "xlm_repr" else name)


def expose_embedding(folder):
    import onnx

    folder = Path(folder)
    path = folder / "repr.onnx"
    if path.exists():
        return path
    model = onnx.load(folder / "model.onnx", load_external_data=False)
    outputs = ["/classifier/Gather_output_0", "/classifier/Tanh_output_0"]
    for name in outputs:
        model.graph.output.append(onnx.helper.make_tensor_value_info(
            name, onnx.TensorProto.FLOAT, ["batch", 768],
        ))
    temp = path.with_suffix(".tmp")
    onnx.save(model, temp)
    temp.replace(path)
    return path


def download_weights(folder, names):
    jobs = []
    for name in names:
        repo, revision, subdir, model_file = SOURCES[name]
        for local, remote in (("model.onnx", model_file), ("tokenizer.json", "tokenizer.json"),
                              ("config.json", "config.json")):
            url = f"https://huggingface.co/{repo}/resolve/{revision}/"
            url += f"{subdir}/{remote}" if subdir else remote
            jobs.append((url, encoder_folder(folder, name) / local))

    def download(job):
        url, path = job
        if path.is_file():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            with urlopen(url, timeout=90) as source, tmp.open("wb") as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(download, dict.fromkeys(jobs)))
    if "xlm_repr" in names:
        expose_embedding(encoder_folder(folder, "xlm_repr"))


class Encoder:
    def __init__(self, path, threads=4, max_tokens=192, embedding=False):
        import json
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = Path(path)
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_tokens)
        pad_id = cfg.get("pad_token_id")
        if pad_id is None:
            pad_id = self.tokenizer.token_to_id("[PAD]") or 0
        self.tokenizer.enable_padding(pad_id=pad_id)
        self.labels = cfg.get("id2label", {})
        self.embedding = embedding
        model_file = expose_embedding(path) if embedding else path / "model.onnx"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_file), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.fields = [inp.name for inp in self.session.get_inputs()]

    def encode(self, texts):
        tokens = self.tokenizer.encode_batch(list(texts))
        values = {
            "input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
            "attention_mask": np.asarray([t.attention_mask for t in tokens], dtype=np.int64),
            "token_type_ids": np.asarray([t.type_ids for t in tokens], dtype=np.int64),
        }
        with threadpool_limits(1):
            outputs = self.session.run(None, {field: values[field] for field in self.fields})
        output = outputs[0]
        if self.embedding:
            pooled = np.column_stack(outputs[1:])
            norm = np.linalg.norm(pooled, axis=1, keepdims=True).clip(1e-8)
            return np.column_stack((output[:, 1] - output[:, 0], pooled / norm))
        if output.ndim == 3:
            mask = values["attention_mask"][:, :, None]
            pool = (output * mask).sum(axis=1) / mask.sum(axis=1).clip(1)
            return (pool / np.linalg.norm(pool, axis=1, keepdims=True).clip(1e-8)).astype(np.float32)
        positive = next((int(i) for i, label in self.labels.items()
                         if label.lower() in {"ai", "chatgpt", "machine", "generated", "fake", "ai-generated"}), 1)
        return output[:, positive] - output[:, 1 - positive]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="weights/encoders")
    parser.add_argument("--names", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    args = parser.parse_args()
    download_weights(args.folder, args.names)
