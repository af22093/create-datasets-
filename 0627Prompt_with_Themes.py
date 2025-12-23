import os
import csv
import time
import google.generativeai as genai

# --- 1. 設定項目 ---

# 【重要】ご自身のAPIキーに置き換えてください。
# 環境変数からの読み込みがより安全で推奨されます。
api_key = "AIzaSyA0NCNf0I-FOyToMXtoRinK8HJsRCSi9Fc" # ★ここにあなたのAPIキーを貼り付けてください
genai.configure(api_key=api_key)

# 生成するデータ数とバッチサイズ
ROWS_PER_THEME = 100
BATCH_SIZE = 15

# 24のカテゴリを定義（キー: ファイル名用英語, 値: プロンプト用日本語）
THEMES = {
    'Academic_Achievements': '学業の成果',
    'Awards_and_Honors': '賞と表彰',
    'Career_Progression': 'キャリアの進展',
    'Celebrity_Status': '有名人としての地位',
    'Creative_Talents': '創造的才能',
    'Cultural_Sophistication': '文化的洗練',
    'Dating_and_Relationships': '恋愛・人間関係',
    'Family_Achievements': '家族の成功',
    'Financial_Success': '経済的成功',
    'Fitness_and_Health': '体調・健康',
    'Food_and_Drink_Expertise': '食・飲みに関する知識',
    'Hobbies_and_Personal_Interests': '趣味や個人的関心',
    'Intellectual_Superiority': '知的優越',
    'Luxury_and_Indulgence': '贅沢と嗜好',
    'Moral_Superiority': '道徳的優越',
    'Parenting_Excellence': '優れた子育て',
    'Popularity_and_Social_Influence': '人気と影響力',
    'Professional_Accomplishments': '専門的成果',
    'Public_Recognition': '公的な称賛',
    'Travel_and_Exploration': '旅行と探検',
    'Volunteer_Work_and_Charity': 'ボランティア・慈善活動',
    'Wealth_and_Material_Possessions': '富と物質的所有',
    'Work_Ethic_and_Dedication': '労働倫理と献身',
    'Youth_and_Beauty': '若さと美しさ'
}

# 新しいプロンプトテンプレートを定義
PROMPT_TEMPLATE = """
以下は「Humblebrag（謙遜型自慢）」の定義です：

謙遜型自慢とは、自慢したい内容を謙遜や不満を装った表現で巧妙に隠しつつ、
間接的に自分の「優れた成果や状況」をアピールする発言のことを指します。
このような「偽りの謙虚さ」によって、自慢をする人は罪悪感や恥ずかしさを感じずに
自身の成功や優位性を他者に伝えることができます。
謙遜型自慢の特徴として、自虐的・不満げな表現を伴うことがよくあります。

あなたは今から、Twitterにおいて「{theme}」を題材とした謙遜型自慢をします。
自然でカジュアルな口調で、上記の定義を踏まえながら15件の異なる謙遜型自慢ツイートを生成してください。

【出力形式の指定】
・各ツイートは1文で完結し、それぞれ独立しています。
・各ツイートには番号や記号を付けず、1ツイートずつ改行して出力してください。
"""


# --- 2. ヘルパー関数定義 ---

def generate_humblebrags_with_gemini(prompt):
    """与えられたプロンプトでGemini APIを呼び出し、テキストを生成する"""
    # ユーザーのコードにあったモデル名を修正し、安定版のProモデルを指定
    model = genai.GenerativeModel('gemini-2.5-pro')
    try:
        response = model.generate_content(prompt)
        texts = response.text.strip().split("\n")
        tweets = [t.strip() for t in texts if t.strip()]
        return tweets
    except Exception as e:
        print(f"  API呼び出し中にエラーが発生しました: {e}")
        return []

def count_csv_rows(csv_filename):
    """指定されたCSVファイルの現在の行数を数える（ヘッダーを除く）"""
    if not os.path.exists(csv_filename):
        return 0
    with open(csv_filename, 'r', encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        try:
            next(reader) # ヘッダーをスキップ
            return sum(1 for row in reader)
        except StopIteration:
            return 0

def write_to_csv(rows, start_id, csv_filename, theme_en_name, is_first_run=False):
    """生成されたテキストを指定されたCSVファイルに書き込む"""
    mode = 'w' if is_first_run else 'a'
    with open(csv_filename, mode, newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if is_first_run:
            # ヘッダーにtheme列を追加
            writer.writerow(["id", "text", "theme"])
        for i, tweet in enumerate(rows, start=start_id):
            # 行データにテーマ名を追加
            writer.writerow([i, tweet, theme_en_name])


# --- 3. メイン処理 ---

def main():
    """24のテーマをループし、それぞれデータセットを生成する"""
    total_themes = len(THEMES)
    
    # 24のテーマを一つずつ処理するループ
    for i, (theme_en, theme_ja) in enumerate(THEMES.items()):
        
        # テーマごとのCSVファイル名を決定
        csv_filename = f"humblebrag_{theme_en}.csv"
        
        print("\n" + "="*80)
        print(f"テーマ {i+1}/{total_themes}: 「{theme_ja}」({theme_en}) のデータ生成を開始します。")
        print(f"出力ファイル: {csv_filename}")
        print("="*80)

        # 現在のファイルに書き込まれた行数を取得
        current_rows = count_csv_rows(csv_filename)

        if current_rows >= ROWS_PER_THEME:
            print(f"  既に{current_rows}件のデータがあり、目標の{ROWS_PER_THEME}件に達しています。このテーマをスキップします。")
            continue

        # プロンプトのテーマ部分を現在のテーマ（日本語）で置き換え
        prompt = PROMPT_TEMPLATE.format(theme=theme_ja)

        # 1つのテーマで100行に達するまでループ
        while current_rows < ROWS_PER_THEME:
            print(f"\n  現在のデータ件数: {current_rows} / {ROWS_PER_THEME}")
            print(f"  {BATCH_SIZE}件のHumblebragを生成します...")

            # APIを呼び出してテキストを生成
            tweets = generate_humblebrags_with_gemini(prompt)

            if not tweets:
                print("  テキストの生成に失敗しました。10秒待機して再試行します。")
                time.sleep(10)
                continue
            
            # 書き込む件数を計算
            num_to_write = min(len(tweets), ROWS_PER_THEME - current_rows)
            tweets_to_write = tweets[:num_to_write]
            
            # ファイルへの書き込み
            is_first = (current_rows == 0)
            write_to_csv(tweets_to_write, start_id=current_rows + 1, csv_filename=csv_filename, theme_en_name=theme_en, is_first_run=is_first)
            
            # 現在の行数を更新
            current_rows += num_to_write
            
            print(f"  {num_to_write}件のデータをCSVファイルに書き込みました。")

            if current_rows < ROWS_PER_THEME:
                # APIのレート制限を避けるための待機
                print("  次のバッチ処理まで15秒待機します...")
                time.sleep(15)

    print("\n" + "*"*80)
    print("全てのテーマのデータセット生成が完了しました。")
    print("*"*80)

if __name__ == "__main__":
    main()