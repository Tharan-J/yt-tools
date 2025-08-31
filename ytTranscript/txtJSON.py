import os
import json

def combine_txt_to_json(folder_path, output_file="combined_transcripts.json"):
    transcripts = {}

    for file in os.listdir(folder_path):
        if file.endswith(".txt"):
            video_id = os.path.splitext(file)[0]  # filename without extension
            with open(os.path.join(folder_path, file), "r", encoding="utf-8") as f:
                transcripts[video_id] = f.read().strip()

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(transcripts, f, ensure_ascii=False, indent=2)

    print(f"✅ Combined transcripts saved to {output_file}")


if __name__ == "__main__":
    folder = input("Enter the transcripts folder path: ").strip()
    combine_txt_to_json(folder)
