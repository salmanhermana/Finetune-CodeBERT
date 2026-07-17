import torch
from transformers import AutoTokenizer, AutoModel

def check_env():
    print("--- Environment Check ---")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA not detected. Training will be slow on CPU.")

def test_codebert():
    print("\n--- CodeBERT Download Test ---")
    model_name = "microsoft/codebert-base"
    try:
        print(f"Downloading tokenizer for {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        print(f"Downloading model for {model_name}...")
        model = AutoModel.from_pretrained(model_name)
        
        print("\nSUCCESS: CodeBERT is ready to use!")
    except Exception as e:
        print(f"\nERROR: Failed to download CodeBERT: {e}")

if __name__ == "__main__":
    check_env()
    test_codebert()
