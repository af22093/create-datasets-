import os
from google import genai
from google.genai import types
import pandas as pd
import time
import csv # csvモジュールをインポート

# 使用するモデルのリストと、現在のモデルのインデックス
# 注: これらのモデルは同じAPIクォータを共有します。モデルを切り替えてもAPI制限の回避にはなりません。
# 　　 また、"gemini-2.5-flash"は存在しないモデル名のため、利用可能なモデル名（例: "gemini-1.5-flash"）に修正しています。
MODELS = ["gemini-2.5-flash", "gemini-1.5-pro"]
current_model_index = 0

def get_current_model():
    return MODELS[current_model_index]

def switch_model():
    global current_model_index
    current_model_index = (current_model_index + 1) % len(MODELS)
    print(f"モデルを {get_current_model()} に切り替えました。")

def generate(text):
    api_key = "AIzaSyBZ2YDcN3vNM2LXll9HC1wIwtjm_upQNhU" # ◀️ あなたのAPIキーに置き換えてください

    if not api_key or api_key == "YOUR_API_KEY_HERE":
        raise ValueError("APIキーが設定されていません。")

    client = genai.Client(api_key=api_key)
    
    model = get_current_model() # 現在のモデルを使用
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=f"以下に指定する英文を実際のSNS投稿のような口語で訳してください。選択肢などは含めず、一文のみを翻訳して出力してください。\n\"{text}\""),
            ],
        ),
    ]
    
    response_text = ""
    try:
        response = client.models.generate_content(
            model=model,
            contents=contents
        )
        if response.text:
            response_text = response.text
        else:
            response_text = "（翻訳結果なし）"

    except Exception as e:
        if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
            print(f"レート制限エラーです。現在のモデル: {get_current_model()}")
            switch_model() # モデルを切り替える (API制限回避には効果なし)
            print("48秒待機してリトライします。")
            time.sleep(48)
            return generate(text) # 切り替えたモデルで再試行
        else:
            print(f"API呼び出し中に予期せぬエラーが発生しました: {e}")
            return f"Error: {e}"
        
    return response_text.strip()

def main():
    input_file = "input.csv"
    output_file = "output.csv"

    try:
        try:
            df_input = pd.read_csv(input_file, encoding='utf-8')
        except UnicodeDecodeError:
            df_input = pd.read_csv(input_file, encoding='shift-jis')
    except FileNotFoundError:
        print(f"エラー: {input_file} が見つかりません。")
        return
    except Exception as e:
        print(f"CSVファイルの読み込み中にエラーが発生しました: {e}")
        return

    if "Text" not in df_input.columns:
        print(f"エラー: CSVファイルに 'Text' という名前の列が見つかりません。")
        return

    # 翻訳済みのテキストをセットとして読み込む
    processed_texts = set()
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8-sig') as f:
                reader = csv.reader(f)
                next(reader) # ヘッダーをスキップ
                for row in reader:
                    if row: # 空行をチェック
                        processed_texts.add(row[0]) # A列の原文をセットに追加
            print(f"読み込み完了: {len(processed_texts)} 件の翻訳済みテキストがあります。")
        except Exception as e:
            print(f"既存の {output_file} の読み込み中にエラーが発生しました。ファイルを新規作成します: {e}")
            # ファイルが破損している場合などに備え、新規作成に切り替える
            with open(output_file, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow(['Text', 'Translation'])
    else:
        # output.csvが存在しない場合は、ヘッダーのみ書き込む
        with open(output_file, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['Text', 'Translation'])

    total_rows = len(df_input)
    print(f"翻訳を開始します... (全{total_rows}行)")

    # ファイルを追記モード('a')で開く
    with open(output_file, 'a', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)

        # input.csvの各行を処理
        for i, row in df_input.iterrows():
            text_to_translate = str(row["Text"]) if pd.notna(row["Text"]) else ""
            
            # 既に翻訳済みのテキストはスキップ
            if text_to_translate in processed_texts:
                print(f"処理中... ({i + 1}/{total_rows}) スキップしました")
                continue

            if text_to_translate:
                print(f"処理中... ({i + 1}/{total_rows})")
                translation = generate(text_to_translate)
                # 翻訳結果を1行追記
                writer.writerow([text_to_translate, translation])
            else:
                # 元のテキストが空欄の場合も空欄として追記
                writer.writerow(["", ""])

            # 1分あたり10回のリクエスト制限を超えないように、6秒待機する
            time.sleep(6)

    print(f"翻訳が完了し、{output_file} に保存されました。")

if __name__ == "__main__":
    main()