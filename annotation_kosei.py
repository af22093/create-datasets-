# calibrate_and_label.py

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import f1_score, brier_score_loss
import matplotlib.pyplot as plt
import os

# ==============================================================================
# ▼▼▼ ユーザー設定セクション ▼▼▼
# ==============================================================================
# 人間によるラベル付けがされた、信頼できる正解データ（校正モデルの学習用）
LABELED_CSV_PATH = 'stress_analysis_results_dataset2.csv'
# 元の全データが含まれるCSVファイル（最終的な出力用）
ALL_DATA_CSV_PATH = 'output.csv' 
# スクリプト1で生成された、スコア付きのCSVファイル
SCORES_INPUT_PATH = 'output_gemini_scores.csv'

# 最終的な結果をすべて結合して出力するファイル
FINAL_OUTPUT_PATH = 'final_calibrated_results_output.csv'
# 信頼度曲線のグラフを保存するファイル名
RELIABILITY_PLOT_PATH = 'reliability_diagram2.png'

# 各CSVファイルの列名を指定
TEXT_COLUMN = '質問文'  # LABELED_CSV_PATH のテキスト列
HUMAN_LABEL_COLUMN = 'ラベル' # LABELED_CSV_PATH の正解ラベル列
TEXT_COLUMN_ALL = 'text' # ALL_DATA_CSV_PATH と SCORES_INPUT_PATH のテキスト列

# 正解ラベルの値をマッピング
LABEL_MAPPING = {'ストレスあり': 1, 'ストレスなし': 0}

# 閾値最適化のための目標陽性率
TARGET_PREVALENCE = 0.74
# ==============================================================================

def plot_reliability_diagram(y_true, prob_list, legend_list, output_path):
    """信頼度曲線（Reliability Diagram）をプロットして保存する関数"""
    plt.figure(figsize=(8, 8))
    plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")

    for i, y_prob in enumerate(prob_list):
        fraction_of_positives, mean_predicted_value = calibration_curve(y_true, y_prob, n_bins=10, strategy='uniform')
        brier = brier_score_loss(y_true, y_prob)
        plt.plot(mean_predicted_value, fraction_of_positives, "s-", label=f"{legend_list[i]} (Brier: {brier:.3f})")

    plt.ylabel("Fraction of positives (Actual Probability)")
    plt.xlabel("Mean predicted value (Predicted Probability)")
    plt.ylim([-0.05, 1.05])
    plt.title('Calibration Curve (Reliability Diagram)')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(output_path)
    print(f"信頼度曲線を '{output_path}' に保存しました。")
    plt.close()

def main_calibrate_and_label():
    """ロジスティック回帰による校正と最終ラベリングのメイン関数"""
    print("--- 確率校正と最終ラベリング処理を開始します ---")

    # --- 1. 必要なファイルの読み込み ---
    paths = [LABELED_CSV_PATH, ALL_DATA_CSV_PATH, SCORES_INPUT_PATH]
    if not all(os.path.exists(p) for p in paths):
        print(f"エラー: 必要なファイルが見つかりません。{paths} を確認してください。")
        return
    
    df_labeled = pd.read_csv(LABELED_CSV_PATH)
    df_all_data = pd.read_csv(ALL_DATA_CSV_PATH)
    df_scores = pd.read_csv(SCORES_INPUT_PATH)
    print("各入力ファイルを読み込みました。")

    # --- 2. 校正用データの準備 ---
    # 正解ラベルを 1/0 に変換
    df_labeled['human_label'] = df_labeled[HUMAN_LABEL_COLUMN].map(LABEL_MAPPING)
    df_labeled.dropna(subset=['human_label'], inplace=True)
    df_labeled['human_label'] = df_labeled['human_label'].astype(int)

    # 正解データにGeminiの生スコアをマージ
    # まず、マージだけを行った中間的なDataFrameを作成する
    df_merged_before_dropna = pd.merge(df_labeled, df_scores, left_on=TEXT_COLUMN, right_on=TEXT_COLUMN_ALL, how='left')
    
    # 次に、スコアが欠損している行を削除して、最終的な校正データを作成する
    df_calibration = df_merged_before_dropna.dropna(subset=['stress_prob'])

    # ▼▼▼【デバッグコード】ここから ▼▼▼
    print("\n--- デバッグ情報 ---")
    print(f"元のラベル付きデータ件数: {len(df_labeled)}")
    print(f"Geminiスコアデータ件数: {len(df_scores)}")
    print(f"テキスト内容で結合した後のデータ件数（スコア欠損含む）: {len(df_merged_before_dropna)}")
    print(f"スコアが存在しなかった（結合に失敗した）行の数: {df_merged_before_dropna['stress_prob'].isnull().sum()}")
    print(f"最終的に有効な校正データ件数: {len(df_calibration)}")
    
    # 結合に失敗したテキストのサンプルを表示
    if df_merged_before_dropna['stress_prob'].isnull().sum() > 0:
        print("\n【警告】以下のテキストはスコアファイルに見つからず、結合に失敗しました：")
        failed_texts = df_merged_before_dropna[df_merged_before_dropna['stress_prob'].isnull()][TEXT_COLUMN].head(5)
        for text in failed_texts:
            print(f" - 「{text[:50]}...」") # テキストの先頭50文字を表示
    print("--------------------\n")
    # ▲▲▲ ここまで ▲▲▲

    if len(df_calibration) < 10:
        print("エラー: 校正に使用できる有効なデータが10件未満です。処理を中止します。")
        return

    print(f"{len(df_calibration)} 件のデータを用いて校正モデルを学習します。")

    # --- 3. ロジスティック回帰による校正モデルの学習 ---
    print("ロジスティック回帰モデルを学習し、確率を校正します。")
    
    # scikit-learnのモデルに入力するため、スコアを2次元配列に変形
    X_cal = df_calibration[['stress_prob']] 
    y_cal = df_calibration['human_label']

    # ロジスティック回帰モデルを初期化して学習
    calibrator = LogisticRegression()
    calibrator.fit(X_cal, y_cal)

    # 全データのスコアを校正
    # .predict_proba() は [クラス0の確率, クラス1の確率] のペアを返すため、[:, 1]でクラス1の確率のみ取得
    all_scores_reshaped = df_scores[[TEXT_COLUMN_ALL]].rename(columns={TEXT_COLUMN_ALL: 'stress_prob'})
    df_scores['p_calibrated'] = calibrator.predict_proba(df_scores[['stress_prob']])[:, 1]

    print("全データのスコア校正が完了しました。")

    # --- 4. 信頼度曲線の描画と評価 ---
    # 校正データセットを使って、校正前後のスコアを評価
    raw_probs = df_calibration['stress_prob']
    calibrated_probs = calibrator.predict_proba(X_cal)[:, 1]
    
    plot_reliability_diagram(
        y_cal, 
        [raw_probs, calibrated_probs], 
        ["Raw Gemini Score", "Calibrated Score (Logistic)"], 
        RELIABILITY_PLOT_PATH
    )

    # --- 5. 閾値最適化 ---
    print("校正済み確率を用いて、最適な閾値を探索します。")
    results = []
    for tau in np.linspace(0, 1, 101):
        # 校正データセットの校正済み確率で評価
        y_pred = (calibrated_probs >= tau).astype(int)
        prevalence_diff = abs(np.mean(y_pred) - TARGET_PREVALENCE)
        f1 = f1_score(y_cal, y_pred, zero_division=0)
        results.append({'tau': tau, 'prevalence_diff': prevalence_diff, 'f1_score': f1})
    
    df_results = pd.DataFrame(results)
    best_candidates = df_results[df_results['prevalence_diff'] <= df_results['prevalence_diff'].min() + 0.02]
    optimal_threshold = best_candidates.loc[best_candidates['f1_score'].idxmax()]['tau']
    print(f"最適な閾値は {optimal_threshold:.2f} に決定しました。")

    # --- 6. 最終的なラベリングとファイル出力 ---
    df_scores['predicted_label'] = (df_scores['p_calibrated'] >= optimal_threshold).astype(int)
    
    # 元の全データに、スコアと予測ラベルをマージ
    df_final = pd.merge(df_all_data, df_scores, left_on=TEXT_COLUMN_ALL, right_on=TEXT_COLUMN_ALL, how='left')
    
    final_prevalence = df_final['predicted_label'].mean()
    print(f"最終的なデータセット全体の陽性率: {final_prevalence:.3f}")
    
    df_final.to_csv(FINAL_OUTPUT_PATH, index=False, encoding='utf-8-sig')
    print(f"--- 全ての処理が完了しました。最終結果は '{FINAL_OUTPUT_PATH}' に保存されました。 ---")
    print("\n最終結果のサンプル:")
    print(df_final.head())

if __name__ == "__main__":
    # 実行前に、必要なCSVファイルが揃っているか確認してください
    main_calibrate_and_label()