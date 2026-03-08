"""
This is the first installment of our series where we build a high performance LLM inference engine from scratch. 
In this part, we will implement a simple version of the engine that can run on a single CPU core. We will focus on the core components of the engine, such as the model loading, tokenization, and inference loop.

The Problem: How does an LLM generate text?
 1. Tokenize the input prompt (e.g., "Hello, how are you?") into a sequence of token IDs (e.g., [15496, 11, 703, 389]).
 2. Feed the token IDs into the model to get the output logits.
 3. Choose the most likely next token (greedy decoding) or sample from the distribution of the next token.
 4. Append the chosen token to the input sequence and repeat the process until a stopping criterion is met 
    (e.g., a special end-of-sequence token is generated or a maximum length is reached).
"""
import torch
import time
from transformers import AutoTokenizer, AutoModelForCausalLM

def generate_naive(prompt, model, tokenizer, max_new_tokens = 50, device = "cuda"):
    # step 1: tokenize the input prompt
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    generated_ids = input_ids[0].tolist()  # start with the input token IDs
    
    for _ in range(max_new_tokens):
        # step 2: feed the token IDs into the model to get the output logits
        current_ids = torch.tensor([generated_ids], device=device)
        with torch.no_grad():
            outputs = model(current_ids)
            logits = outputs.logits
        
        # step 3: choose the most likely next token (greedy decoding)
        next_token_logits = logits[0, -1, :]  # get the logits for the last token
        next_token_id = torch.argmax(next_token_logits).item()  # get the token ID as a Python integer
        
        # step 4: append the chosen token to the input sequence
        generated_ids.append(next_token_id)
        
        # check for end-of-sequence token 
        if next_token_id == tokenizer.eos_token_id:
            break
    
    # decode the generated token IDs back to text
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens = True)
    return generated_text


if __name__ == "__main__":
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    
    prompt = " The meaning of life is "
    response = generate_naive(prompt, model, tokenizer, max_new_tokens=50, device=device)
    print(f"Prompt: {prompt}\nResponse: {response}")
    
    # Quick Benchmark
    start_time = time.time()
    for _ in range(10):
        response = generate_naive(prompt, model, tokenizer, max_new_tokens=50, device=device)
    end_time = time.time()
    print(f"Average generation time for 50 tokens: {(end_time - start_time) / 10:.2f} seconds")