from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time

app = FastAPI()

model = AutoModelForCausalLM.from_pretrained("distilgpt2", torch_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

if torch.cuda.is_available():
    model = model.to("cuda")

class InferenceRequest(BaseModel):
    prompt: str
    max_length: int = 50

class InferenceResponse(BaseModel):
    text: str
    latency_ms: float

@app.post("/generate", response_model=InferenceResponse)
async def generate(request: InferenceRequest):
    start = time.time()
    
    inputs = tokenizer(request.prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=request.max_length,
            pad_token_id=tokenizer.pad_token_id
        )
    
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    latency = (time.time() - start) * 1000
    
    return InferenceResponse(text=text, latency_ms=latency)

@app.get("/health")
async def health():
    return {"status": "healthy"}
