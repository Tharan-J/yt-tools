import os
import re
import json
from datetime import datetime
from pytube import Playlist
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound

def extract_video_id(url: str) -> str:
    """Extracts the video ID from a YouTube URL."""
    match = re.search(r"v=([a-zA-Z0-9_-]{11})", url)
    return match.group(1) if match else None

def get_transcripts(url, lang='en'):
    api = YouTubeTranscriptApi()
    transcripts = {}

    # detect single vs playlist
    if "playlist" in url:
        playlist = Playlist(url)
        print(f"Found {len(playlist.video_urls)} videos in playlist.")
        video_urls = playlist.video_urls
    else:
        video_id = extract_video_id(url)
        if not video_id:
            print("❌ Invalid YouTube URL")
            return {}
        video_urls = [url]

    # create folder for today
    today_folder = datetime.today().strftime("%Y-%m-%d")
    os.makedirs(today_folder, exist_ok=True)

    for vid_url in video_urls:
        video_id = extract_video_id(vid_url)
        try:
            fetched_transcript = api.fetch(video_id, languages=[lang])
            raw_data = fetched_transcript.to_raw_data()
            text = " ".join([entry['text'] for entry in raw_data])

            transcripts[video_id] = text

            # save as text file
            file_path = os.path.join(today_folder, f"{video_id}.txt")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(text)

            print(f"✅ Transcript saved: {file_path}")

        except TranscriptsDisabled:
            print(f"❌ Transcripts disabled for video: {video_id}")
        except NoTranscriptFound:
            print(f"⚠️ No transcript found for video: {video_id}")
        except Exception as e:
            print(f"⚠️ Error fetching transcript for {video_id}: {e}")

    # also save summary JSON inside the date folder
    if transcripts:
        json_path = os.path.join(today_folder, "all_transcripts.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(transcripts, f, ensure_ascii=False, indent=2)
        print(f"\n📂 All transcripts also saved in {json_path}")

    return transcripts


if __name__ == "__main__":
    url = input("Enter YouTube video/playlist URL: ").strip()
    get_transcripts(url, lang='en')
