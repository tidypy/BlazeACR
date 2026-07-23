import sys
from gguf import GGUFReader

def main():
    if len(sys.argv) < 2:
        print("Usage: python dump_gguf_tensors.py <path_to_gguf>")
        sys.exit(1)
        
    reader = GGUFReader(sys.argv[1])
    print("=== Metadata KVs ===")
    for key, field in reader.fields.items():
        print(f"Key: {key}, Type: {field.types}, Value: {field.parts[-1] if field.parts else None}")

if __name__ == "__main__":
    main()
