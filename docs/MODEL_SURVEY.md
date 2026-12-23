# モデル調査メモ（ETT / 時系列予測）

実装・追加検討のためにネット上の公開実装・論文を確認した記録。

## 参照したモデルと出典

- **DLinear / NLinear** (Zeng et al., *Are Transformers Effective for Time Series Forecasting?*, AAAI 2023)
  - 公式コード: <https://github.com/cure-lab/LTSF-Linear>
  - `DLinear.py`（LTSF-Linear / thuml Time-Series-Library）を確認: 入力系列を移動平均（kernel=25）で trend と seasonal に分解し、それぞれ1層の線形層で予測長へ写像する。NLinear は最後の値（または入力末尾）を引いてから線形層に通し、最後に足し戻す。
  - 長期予測ベンチマーク（ETTh1/ETTh2/ETTm1/ETTm2 等）で Transformer 系を上回る強力な線形ベースライン。計算が軽く12か月ローリング評価に向く。
- **PatchTST** (Nie et al., *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers*, ICLR 2023)
  - 公式リポジトリ: <https://github.com/yuqinie98/PatchTST>（HuggingFace Transformers にも PatchTST 実装あり）
  - 時系列をパッチに分割しチャネル独立 Transformer で処理する。ETT で SOTA 報告。ただしパッチ長・チャネル独立・学習コストの設計が重く、本PoCではまず小型TransformerとDLinear系を比較した。
- **TSMixer** (Chen et al., *TSMixer: An All-MLP Architecture for Time Series Forecasting*, KDD 2023)
  - 論文: <https://arxiv.org/abs/2306.09364>
  - 時間方向と特徴量方向の MLP-mixing を交互に重ねる軽量アーキテクチャ。ETT を含む長期予測ベンチマークで線形・Transformer 系を上回る報告。
- **iTransformer** (Liu et al., *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*, ICLR 2024)
  - 公式: <https://github.com/thuml/iTransformer> / Time-Series-Library <https://github.com/thuml/Time-Series-Library>
  - 各変数の時系列全体をトークンとして扱い、変数間の注意を学習する。
- **LightGBM** (Ke et al., NeurIPS 2017)
  - <https://github.com/microsoft/LightGBM>
  - 表形式の特徴量（本PoCの RIDGE/GBM と同じ手作り特徴量 T 設定）に対する高速な木モデル。公開実装でも ETT の油温予測に使われている。

## 本PoCでの追加方針

1. **DLinear(T) / NLinear(T)** を実装。過去168時間の OT 窓を移動平均（kernel=25）で trend/seasonal に分解（DLinear）または末尾値差分（NLinear）し、T時点のカレンダー・負荷特徴を連結して Ridge で ΔOT を予測する（公式の線形層をリッジ回帰で置き換えた軽量版）。
2. **LightGBM(T)** を既存の T 設定特徴量で実装。開発検証で少数の設定（objective l1/l2、葉数、学習率、min_child_samples）を選び、各 fold は固定 rounds で再学習。
3. 既存の Ridge/GBM/MLP/LSTM/Transformer/GreyBox と合わせ、**全モデル等重みアンサンブル (EnsembleV2)** を探索的に評価。
4. **PatchTST / TSMixer** は公式実装の設計を確認したうえで、CPUで回る小型の簡略版を後から追加実装（`advanced.py`）。iTransformer は未実装。

## 実装・評価結果（2026-12）

- **TSMixer / PatchTST-style**: `src/ettpoc/advanced.py` に小さなCPU実装を追加し、主設定T・6/24h・12か月で評価。
  - ETTh1 6h: TSMixer 1.147℃（対最良単純 +13.3%）、PatchTST 1.148℃（+13.3%）
  - ETTh2 6h: TSMixer 2.582℃（+20.5%）、PatchTST 2.571℃（+20.8%）
  - ETTh1 24h: TSMixer 1.726℃（+1.9%）、PatchTST 1.794℃（−2.0%）
  - ETTh2 24h: TSMixer 3.147℃（+3.1%）、PatchTST 3.172℃（+2.3%）
  - 既存のRidge/GBM/LightGBM/Ensembleを超える改善は得られなかった（24時間先の改善には至らず）。PatchTSTは簡略化した共同チャネルパッチ実装・単一seed・追加チューニングなし。

## 試して不採用だったもの

- **LightGBM `linear_tree=True`**: 開発検証（2017-03〜06）では ETTh2 24h の検証MAEが 3.043→3.007℃に改善したが、12か月テストでは 3.119→**3.926℃**（対persistence −20.9%）と大きく悪化し、EnsembleV2も劣化した。線形葉の外挿がテスト年の水準変動で暴れたため。最終グリッドから除外。
- **開発検証で選んだ重みの3モデルブレンド（Ridge/GBM/LightGBM）**: 単純格子で重みを検証MAE最小化（ETTh2 24hは0.6/0.3/0.1など）。テストでは ETTh1 24h 1.664℃（Ridge単体1.634℃より悪化）、ETTh2 24h 3.068℃（EnsembleV1 3.032℃より悪化）、ETTh2 6h 1.997℃（LightGBM 1.999℃とほぼ同等）。安定した改善なしとして不採用。
- **確率ベースアラート（分位点上限、`prob_alerts.py`）**: 24h点予測の早期警告は20%（Ridge 6.7%）だが、delta-OTの90%分位点回帰（GBM/HGB、q90 raw）の上限OTが閾値を超えたら発報すると、ETTh2で早期警告100%（CI 100–100%）、12h以上73.3%、precision 0.720、誤報3.04回/月。同じ誤報近傍（3.29回/月）の現在OT閾値下げ（早期93.3%・12h以上46.7%・precision 0.719）と比べ、12h以上の先行警告で優位。直近60日を分割校正に使うq90 conformalは早期100%・12h以上86.7%・誤報3.97回/月。6hは点予測GBM(T)（早期60%・誤報0.51回/月）が低誤報域で優位。実コスト・実故障ラベルでの検証はなく、探索的（付録A7）。
- **コスト比で開発選択した24hアラート閾値（`cost_alerts.py`、不採用）**: 開発4か月の検証でコスト比2〜20倍のオフセットを選ぶと全比で-2℃になり、評価年では早期53.3%・12h以上33.3%・誤報1.86回/月。offset 0の早期100%・12h以上73.3%・誤報3.04回/月より悪化し、閾値の開発選択は採用しない（負の結果として記録）。
- **PatchTST / TSMixer**: 小型CPU実装まで完了。上記の通り改善なし。**iTransformer は未実装**（設計・論文のみ確認）。

## 注意

これらは既存の主検定（Ridge(T), H=6/24, 対 persistence, Holm 4検定）とは別の探索的比較。主モデル・主結果の主張は変更しない。
