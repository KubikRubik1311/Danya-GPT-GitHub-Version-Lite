"""Export a trained Danya GPT checkpoint for browser-side JavaScript inference."""
import argparse, base64, json
from pathlib import Path
import torch

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="danya_gpt_core.pt")
    p.add_argument("--out",default="browser_model.json")
    a=p.parse_args()
    ckpt=torch.load(a.model,map_location="cpu",weights_only=False)
    weights={}
    for name,tensor in ckpt["model_state"].items():
        if name.endswith(".attn.mask"): continue
        raw=bytes(tensor.detach().cpu().contiguous().to(torch.float32).reshape(-1).view(torch.uint8).tolist())
        weights[name]={"shape":list(tensor.shape),"data":base64.b64encode(raw).decode("ascii")}
    payload={"format":"danya-browser-transformer-v1","step":int(ckpt.get("step",0)),
             "config":ckpt["config"],"tokenizer":ckpt["tokenizer"],"weights":weights}
    Path(a.out).write_text(json.dumps(payload,separators=(",",":"),ensure_ascii=False),encoding="utf-8")
    print(f"Экспортировано: {a.out}; шаг обучения: {payload['step']}; тензоров: {len(weights)}")
if __name__=="__main__": main()
