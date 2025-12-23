# calibrate_and_label.py

import pandas as pd
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score
import os

# ==============================================================================
# ▼▼▼ ユーザー設定セクション ▼▼▼
# ==============================================================================
# 元のデータが含まれるCSVファイル
INPUT_CSV_PATH = 'output.csv'
# スクリプト1で生成された、スコア付きのCSVファイル
SCORES_INPUT_PATH = 'output_gemini_scores.csv'
# 最終的な結果をすべて結合して出力するファイル
FINAL_OUTPUT_PATH = 'final_annotated_results_output.csv'

TEXT_COLUMN = 'text'
HUMAN_LABEL_COLUMN = 'label_human'

# 【重要】あなたの手動アノテーション済みデータにおける「ストレスあり(1)」の
# 実際の割合に合わせて、この値を設定してください。
TARGET_PREVALENCE = 0.74
# ==============================================================================

def main_calibrate_and_label():
    """確率校正と最終ラベリングのメイン関数"""
    print("--- 確率校正と最終ラベリング処理を開始します ---")

    # --- 1. 必要なファイルの読み込み ---
    if not os.path.exists(INPUT_CSV_PATH) or not os.path.exists(SCORES_INPUT_PATH):
        print(f"エラー: 必要なファイルが見つかりません。'{INPUT_CSV_PATH}' と '{SCORES_INPUT_PATH}' を確認してください。")
        return
    df_input = pd.read_csv(INPUT_CSV_PATH)
    df_scores = pd.read_csv(SCORES_INPUT_PATH)
    print("入力ファイルとスコアファイルを読み込みました。")

    # --- 2. 校正データの準備とチェック ---
    if HUMAN_LABEL_COLUMN not in df_input.columns:
        print(f"警告: 手動ラベル列 '{HUMAN_LABEL_COLUMN}' が見つかりません。校正はスキップされます。")
        run_calibration = False
    else:
        df_calibration_source = df_input[df_input[HUMAN_LABEL_COLUMN].notna()]
        if len(df_calibration_source) < 10:
            print(f"警告: 有効な手動ラベル付きデータが10件未満です。校正はスキップされます。")
            run_calibration = False
        else:
            df_calibration = pd.merge(df_calibration_source, df_scores, on=TEXT_COLUMN, how='left').dropna(subset=['stress_prob'])
            actual_prevalence = df_calibration[HUMAN_LABEL_COLUMN].mean()
            print(f"校正用データ {len(df_calibration)} 件を準備しました。実際の陽性率: {actual_prevalence:.3f}")
            if not np.isclose(actual_prevalence, TARGET_PREVALENCE, atol=0.01):
                print(f"  - 警告: 設定された目標陽性率 ({TARGET_PREVALENCE:.3f}) と実際の陽性率が異なります。")
            run_calibration = True

    # --- 3. 確率校正と閾値最適化 ---
    if run_calibration:
        print("確率校正と閾値最適化を実行します。")
        iso_reg = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(df_calibration['stress_prob'], df_calibration[HUMAN_LABEL_COLUMN])
        df_scores['p_calibrated'] = iso_reg.predict(df_scores['stress_prob'])
        
        results = []
        p_calibrated_for_eval = iso_reg.predict(df_calibration['stress_prob'])
        for tau in np.linspace(0, 1, 101):
            y_pred = (p_calibrated_for_eval >= tau).astype(int)
            prevalence_diff = abs(np.mean(y_pred) - TARGET_PREVALENCE)
            f1 = f1_score(df_calibration[HUMAN_LABEL_COLUMN], y_pred, zero_division=0)
            results.append({'tau': tau, 'prevalence_diff': prevalence_diff, 'f1_score': f1})
        
        df_results = pd.DataFrame(results)
        best_candidates = df_results[df_results['prevalence_diff'] <= df_results['prevalence_diff'].min() + 0.02]
        optimal_threshold = best_candidates.loc[best_candidates['f1_score'].idxmax()]['tau']
        print(f"最適な閾値は {optimal_threshold:.2f} に決定しました。")
    else:
        df_scores['p_calibrated'] = df_scores['stress_prob']
        optimal_threshold = 0.5
        print(f"校正をスキップしたため、デフォルトの閾値 {optimal_threshold} を使用します。")

    # --- 4. 最終ラベリングとファイル出力 ---
    df_scores['predicted_label'] = (df_scores['p_calibrated'] >= optimal_threshold).astype(int)
    df_final = pd.merge(df_input, df_scores, on=TEXT_COLUMN, how='left')
    
    final_prevalence = df_final['predicted_label'].mean()
    print(f"最終的なデータセット全体の陽性率: {final_prevalence:.3f}")
    
    df_final.to_csv(FINAL_OUTPUT_PATH, index=False, encoding='utf-8-sig')
    print(f"--- 全ての処理が完了しました。最終結果は '{FINAL_OUTPUT_PATH}' に保存されました。 ---")
    print("\n最終結果のサンプル:")
    print(df_final.head())

if __name__ == "__main__":
    main_calibrate_and_label()