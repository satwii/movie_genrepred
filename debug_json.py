
with open('notebooks/02_Experiments.ipynb', 'r', encoding='utf-8') as f:
    content = f.read()
idx = content.rfind('\"metadata\"')
print(f"Index: {idx}")
if idx != -1:
    print("--- CONTENT AROUND METADATA ---")
    sub = content[idx-50:]
    print(repr(sub))
    print("--- END ---")
else:
    print("Metadata not found")
