import os
import re
import base64
import tempfile
from pathlib import Path
from datetime import datetime
import httpx
import gradio as gr
import edge_tts
from opencc import OpenCC
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=True)

api_key = (
    os.getenv("API_KEY")
    or os.getenv("OPENAI_API_KEY")
    or os.getenv("IAI_API_KEY")
    or os.getenv("GROQ_API_KEY")
)
if not api_key:
    raise RuntimeError("找不到 API 金鑰！請確認 .env 中的 API_KEY 已填入並存檔。")

base_url = (
    os.getenv("LLM_API_URL")
    or os.getenv("OPENAI_BASE_URL")
    or "https://www.iai.nkust.edu.tw/aihub/v1/"
)
LLM_MODEL = os.getenv("MODEL_NAME") or os.getenv("LLM_MODEL") or "Furen-large"

# 若有額外設定 GROQ_API_KEY，優先用 Groq 跑高速 Whisper 辨識
groq_key = os.getenv("GROQ_API_KEY")
if groq_key:
    asr_client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=groq_key)
    ASR_MODEL = os.getenv("ASR_MODEL") or "whisper-large-v3"
else:
    asr_client = OpenAI(
        base_url=base_url,
        api_key=api_key,
        http_client=httpx.Client(verify=False, timeout=120.0),
    )
    ASR_MODEL = os.getenv("ASR_MODEL") or "Asr"

client = OpenAI(
    base_url=base_url,
    api_key=api_key,
    http_client=httpx.Client(verify=False, timeout=120.0),
)

cc = OpenCC("s2twp")


def clean_markdown_for_tts(text: str) -> str:
    """移除 Markdown 符號，避免語音合成念出星號或井字號"""
    text = re.sub(r"[#*`>|_~\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:600]  # 限制朗讀長度以加快生成速度


async def synthesize_speech(text: str) -> str | None:
    """使用 edge-tts 將重點摘要轉為台灣中文語音"""
    clean_text = clean_markdown_for_tts(text)
    if not clean_text:
        return None
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp_path = tmp_file.name
    tmp_file.close()
    communicate = edge_tts.Communicate(clean_text, voice="zh-TW-HsiaoChenNeural")
    await communicate.save(tmp_path)
    return tmp_path


def transcribe_and_polish(audio_path: str) -> str:
    """步驟 1：語音轉文字（Whisper API 或 Furen-omni 多模態）+ OpenCC 繁中 + LLM 標點校對"""
    raw_text = ""

    # 路線 A：標準 Whisper /audio/transcriptions 端點
    try:
        with open(audio_path, "rb") as f:
            transcript = asr_client.audio.transcriptions.create(
                model=ASR_MODEL,
                file=f,
            )
        raw_text = transcript.text.strip()
        print(f"Whisper 端點辨識成功（{ASR_MODEL}）")
    except Exception as e:
        print(f"Whisper 端點無法使用，改用 Furen-omni 音訊辨識... ({e})")

    # 路線 B：若校內 /audio/transcriptions 端點被擋，改用 Furen-omni 讀取音檔
    if not raw_text:
        try:
            with open(audio_path, "rb") as f:
                audio_b64 = base64.b64encode(f.read()).decode("utf-8")
            ext = Path(audio_path).suffix.lstrip(".").lower() or "wav"
            if ext == "m4a":
                ext = "mp4"

            omni_resp = client.chat.completions.create(
                model="Furen-omni",
                temperature=0.1,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "請將這段語音完整逐字轉錄成文字，只輸出逐字稿內容，不要加任何解釋或摘要。",
                            },
                            {
                                "type": "input_audio",
                                "input_audio": {"data": audio_b64, "format": ext},
                            },
                        ],
                    }
                ],
            )
            raw_text = omni_resp.choices[0].message.content.strip()
            print("Furen-omni 音訊辨識成功")
        except Exception as omni_err:
            raise RuntimeError(
                "高科大伺服器目前未開放此金鑰的語音辨識端點。"
                "請在 .env 新增一行 GROQ_API_KEY=gsk_你的免費金鑰（至 console.groq.com 免費申請）即可解決！"
                f"\n詳細原因：{omni_err}"
            )

    raw_text = cc.convert(raw_text)

    # 透過 LLM 加上標點並修正中英夾雜專有名詞（不更動原意）
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是專業逐字稿校對員。請為以下語音辨識逐字稿加上正確的繁體中文標點符號、"
                    "分段並修正明顯的同音錯字或英文專有名詞大小寫，嚴禁增減內容或擅自總結。"
                ),
            },
            {"role": "user", "content": raw_text},
        ],
    )
    return cc.convert(resp.choices[0].message.content.strip())


def summarize_notes(transcript: str, mode: str) -> str:
    """步驟 2：根據課堂或會議模式萃取重點與待辦事項"""
    if mode == "課堂筆記模式 (Lecture Notes)":
        instruction = (
            "請將以下課堂逐字稿整理成結構化繁體中文筆記，包含：\n"
            "### 1. 課程主題與核心摘要（3句話以內）\n"
            "### 2. 關鍵知識點條列\n"
            "### 3. 作業／考試／課後待辦事項（使用 Markdown 表格列出：事項、要求細節、截止時間；若無則填「無明確提及」）"
        )
    else:
        instruction = (
            "請將以下會議逐字稿整理成結構化繁體中文會議紀錄，包含：\n"
            "### 1. 會議結論摘要（3句話以內）\n"
            "### 2. 討論重點條列\n"
            "### 3. 決議與待辦事項 Action Items（使用 Markdown 表格列出：待辦事項、負責人、期限；若未指定則填「待確認」）"
        )

    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.3,
        messages=[
            {"role": "system", "content": instruction},
            {"role": "user", "content": transcript},
        ],
    )
    return cc.convert(resp.choices[0].message.content.strip())


def export_markdown(transcript: str, summary: str) -> str:
    """匯出成可下載的 Markdown 檔案"""
    os.makedirs("exports", exist_ok=True)
    filename = f"exports/notes_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"# 語音重點與待辦整理報告\n\n{summary}\n\n---\n\n## 完整逐字稿\n\n{transcript}\n")
    return filename


async def process_audio(audio_path: str, mode: str):
    if not audio_path:
        raise gr.Error("請先錄製語音或上傳音檔！")
    polished_transcript = transcribe_and_polish(audio_path)
    summary = summarize_notes(polished_transcript, mode)
    tts_path = await synthesize_speech(summary)
    md_file = export_markdown(polished_transcript, summary)
    return polished_transcript, summary, tts_path, md_file


def ask_transcript(question: str, transcript: str, history: list):
    if not transcript.strip():
        raise gr.Error("請先上傳音檔並完成逐字稿轉錄，再進行提問！")
    if not question.strip():
        return "", history

    resp = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一個精準的逐字稿問答助理。請嚴格根據下方提供的【逐字稿內容】回答使用者的問題，"
                    "使用繁體中文回答；若逐字稿中沒有提到相關資訊，請直接說明「錄音內容中未提及此資訊」，切勿編造。\n\n"
                    f"【逐字稿內容】\n{transcript}"
                ),
            },
            {"role": "user", "content": question},
        ],
    )
    answer = cc.convert(resp.choices[0].message.content.strip())
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    return "", history


with gr.Blocks(title="Smart Lecture & Meeting Notes Organizer") as demo:
    gr.Markdown(
        "# 課堂／會議錄音重點與待辦整理器\n"
        "結合 **Whisper ASR + OpenCC 繁中校對 + LLM 結構化萃取 + 逐字稿 Q&A + TTS 語音播報**"
    )

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="1. 錄音或上傳課堂／會議音檔（WAV / MP3 / M4A）",
            )
            mode_radio = gr.Radio(
                choices=["課堂筆記模式 (Lecture Notes)", "會議紀錄模式 (Meeting Minutes)"],
                value="會議紀錄模式 (Meeting Minutes)",
                label="2. 選擇整理模式",
            )
            run_btn = gr.Button("開始轉錄與萃取重點", variant="primary")
            tts_output = gr.Audio(label="重點摘要語音播報", autoplay=False)
            download_file = gr.File(label="下載完整 Markdown 筆記 (.md)")

        with gr.Column(scale=2):
            summary_output = gr.Markdown(label="重點摘要與待辦事項")
            transcript_output = gr.Textbox(
                label="校對後繁體中文逐字稿（可直接編輯微調）",
                lines=8,
            )

    gr.Markdown("---\n### 3. 針對錄音內容追問（Transcript Q&A）")
    chatbot = gr.Chatbot(height=240, label="逐字稿問答紀錄")
    with gr.Row():
        q_input = gr.Textbox(
            placeholder="例如：誰負責下週的簡報？作業截止日期是什麼時候？",
            label="輸入問題",
            scale=4,
        )
        ask_btn = gr.Button("送出提問", scale=1)

    run_btn.click(
        fn=process_audio,
        inputs=[audio_input, mode_radio],
        outputs=[transcript_output, summary_output, tts_output, download_file],
    )
    ask_btn.click(
        fn=ask_transcript,
        inputs=[q_input, transcript_output, chatbot],
        outputs=[q_input, chatbot],
    )
    q_input.submit(
        fn=ask_transcript,
        inputs=[q_input, transcript_output, chatbot],
        outputs=[q_input, chatbot],
    )

if __name__ == "__main__":
    demo.launch()