from transformers import pipeline
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import json
model_name = "dslim/bert-base-NER"
nlp = pipeline("ner", model=model_name,tokenizer=model_name,aggregation_strategy="simple")
input_folder = Path("data")
output_folder = Path("outputs")  
output_folder.mkdir(parents=True, exist_ok=True)
text_files = list(input_folder.glob("*.txt"))
if not text_files:
    print("⚠️ No .txt files found in 'data' folder.")
    exit()
all_results = []          # To store results of all files
entity_counts = Counter() # To count total entities
for file in text_files:
    print(f"\n📄 Processing file: {file.name}")
    text = file.read_text(encoding="utf-8").strip()

    if not text:
        print(f"⚠️ Skipping empty file: {file.name}")
        continue

    # 5️⃣ Run NER
    entities = nlp(text)

    # 6️⃣ Store results for this file
    file_result = {"file": file.name, "entities": []}

    for ent in entities:
        entity_data = {
            "entity": ent["entity_group"],
            "text": ent["word"],
            "score": round(float(ent["score"]), 3)
        }
        file_result["entities"].append(entity_data)
        entity_counts[ent["entity_group"]] += 1

    all_results.append(file_result)

# 7️⃣ Save results to JSON
json_path = output_folder / "ner_results.json"
with json_path.open("w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)

print(f"\n✅ All NER results saved to: {json_path}")

# 8️⃣ Save entity counts as CSV
df_counts = pd.DataFrame(entity_counts.items(), columns=["Entity", "Count"])
csv_path = output_folder / "entity_counts.csv"
df_counts.to_csv(csv_path, index=False)
print(f"✅ Entity counts saved to: {csv_path}")

print("\n🎉 Done! All files processed successfully.")
