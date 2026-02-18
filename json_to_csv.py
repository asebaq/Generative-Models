import json
import pandas as pd
import os

def convert_json_to_csv(json_path, csv_path):
    print(f"Reading JSON from {json_path}...")
    with open(json_path, 'r') as f:
        data = json.load(f)

    rows = []
    for img in data['images']:
        row = {
            'filename': img['filename'],
            'split': img['split'],
            'imgid': img['imgid']
        }
        # Extract sentences
        for i, sent in enumerate(img['sentences']):
            if i >= 5: break # Keep standard 5 captions
            row[f'sent{i+1}'] = sent['raw']
        
        # Determine class from filename (e.g., 'airport_1.jpg' -> 'airport')
        # This is useful for the Zero-Shot/OA task later
        filename = img['filename']
        if '_' in filename:
            row['label'] = filename.rsplit('_', 1)[0]
        else:
            row['label'] = 'unknown'

        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"Generated DataFrame with {len(df)} rows.")
    print(df.head())
    
    print(f"Saving to {csv_path}...")
    df.to_csv(csv_path, index=False)
    print("Done.")

if __name__ == "__main__":
    json_path = '/home/asebaq/dev/Generative-Models/RSICD_optimal/dataset_rsicd.json'
    csv_path = '/home/asebaq/dev/Generative-Models/RSICD_optimal/dataset_rsicd.csv'
    if os.path.exists(json_path):
        convert_json_to_csv(json_path, csv_path)
    else:
        print(f"Error: {json_path} not found.")
