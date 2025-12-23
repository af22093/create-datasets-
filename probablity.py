# get_scores.py

import pandas as pd
import google.generativeai as genai
import json
import time
import os
from tqdm import tqdm

# ==============================================================================
# ▼▼▼ ユーザー設定セクション ▼▼▼
# ==============================================================================
API_KEY = "AIzaSyD6H-ofErtAjIKuCTCi3ixiVodGCR5QYt0"  # ★★★★★ ここにご自身のAPIキーを入力してください ★★★★★
INPUT_CSV_PATH = 'all_merged.csv'
TEXT_COLUMN = 'text'
# 【重要】スコアを保存・再開するための中間ファイル
SCORES_OUTPUT_PATH = 'bragging_gemini_scores.csv'
# ==============================================================================

def get_stress_score_from_gemini(text: str, retries=3, delay=5) -> float | None:
    """Gemini APIを呼び出し、テキストがストレスを与える確率スコアを取得する。"""
    if not isinstance(text, str) or not text.strip(): return None
    prompt = f'''
    Definition: A "stressful" text is defined as content that is likely to evoke negative feelings in the reader, such as discomfort, anxiety, anger, or sadness.
    Analyze the following Japanese text and provide a probability score indicating how stressful it is.
    The output must be a JSON object with one key: "stress_prob": A float value between 0.0 and 1.0.
    Text: "{text}"
    '''
    model = genai.GenerativeModel('gemini-2.5-flash')
    for i in range(retries):
        try:
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(temperature=0.0, response_mime_type="application/json")
            )
            return json.loads(response.text).get('stress_prob')
        except Exception as e:
            print(f"API Error for text '{str(text)[:30]}...': {e}. Retrying ({i+1}/{retries})...")
            time.sleep(delay)
    print(f"Failed to process text after {retries} retries: '{str(text)[:30]}...'")
    return None

def main_get_scores():
    """スコアリング処理のメイン関数"""
    print("--- スコアリング処理を開始します ---")
    if API_KEY == "YOUR_GEMINI_API_KEY":
        print("警告: Gemini APIキーが設定されていません。")
        return
    genai.configure(api_key=API_KEY)

    if not os.path.exists(INPUT_CSV_PATH):
        print(f"エラー: 入力ファイルが見つかりません: {INPUT_CSV_PATH}")
        return
        
    df_input = pd.read_csv(INPUT_CSV_PATH).dropna(subset=[TEXT_COLUMN])
    unique_texts = df_input[[TEXT_COLUMN]].drop_duplicates()
    print(f"入力ファイルから {len(unique_texts)} 件のユニークなテキストを読み込みました。")

    if os.path.exists(SCORES_OUTPUT_PATH):
        print(f"既存のスコアファイル '{SCORES_OUTPUT_PATH}' を読み込み、未処理のテキストから再開します。")
        df_scores = pd.read_csv(SCORES_OUTPUT_PATH)
    else:
        print(f"スコアファイルが存在しないため、新規に '{SCORES_OUTPUT_PATH}' を作成します。")
        df_scores = pd.DataFrame(columns=[TEXT_COLUMN, 'stress_prob'])
        df_scores.to_csv(SCORES_OUTPUT_PATH, index=False, encoding='utf-8-sig')

    processed_texts = set(df_scores[TEXT_COLUMN])
    df_to_process = unique_texts[~unique_texts[TEXT_COLUMN].isin(processed_texts)]

    if len(df_to_process) == 0:
        print("すべてのテキストは既に処理済みです。")
    else:
        print(f"{len(df_to_process)} 件の新しいテキストを処理します。")
        for _, row in tqdm(df_to_process.iterrows(), total=len(df_to_process), desc="Scoring Texts"):
            text = row[TEXT_COLUMN]
            score = get_stress_score_from_gemini(text)
            pd.DataFrame([{TEXT_COLUMN: text, 'stress_prob': score}]).to_csv(
                SCORES_OUTPUT_PATH, mode='a', header=False, index=False, encoding='utf-8-sig'
            )
    print(f"--- スコアリング処理が完了しました。結果は '{SCORES_OUTPUT_PATH}' に保存されています。 ---")

if __name__ == "__main__":
    main_get_scores()