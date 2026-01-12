# E資格（E2026#1）Study Lab

E資格（E2026#1）に向けた学習メモと、PyTorchでの実装確認（shape・勾配・学習ループ・指標など）をまとめるリポジトリ。

> 注意：
> - 本番試験の問題内容を再現・共有する意図はありません（学習の一般知識・自作メモ・自作コードのみ）。
> - 有償教材の本文コピペ等も入れない方針。

## 目的
- シラバス項目を「説明できる」状態にする（定義→用途→式→ひっかけ）
- 模試/問題集で落とした論点を `docs/02_mistake_log.md` に集約して潰す
- PyTorchで「shape/勾配/学習ループ」を手元で確かめ、理解を固定する

## 構成
- `docs/` : 学習メモ（チェックリスト解、間違いノート、重要式、進捗）
- `notebooks/` : 試行用ノートブック（可視化・小実験）
- `src/` : 再利用する最小実装（学習ループ、モデル、指標、ユーティリティ）
- `scripts/` : 実行スクリプト（MNISTなどで動作確認）
- `configs/` : 設定（任意）
- `data/` / `outputs/` : データ・生成物置き場（Git管理しない）

## セットアップ（例）
### pip/venv の場合
```bash
python -m venv .venv
# Windows:
# .venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### uv を使う場合（任意）
```bash
uv venv
uv pip install -r requirements.txt
```

## 使い方（例）
### 1) 最小学習ループの動作確認
```bash
python scripts/train_mnist.py
```

### 2) 指標の確認（Accuracy/F1/IoUなど）
```bash
python scripts/eval_metrics.py
```

## 学習の運用ルール（おすすめ）
- 問題を落としたら必ず `docs/02_mistake_log.md` に記録
  - 論点 / なぜ間違えた / 次回の判断軸（キーワード）を書く
- 式は `docs/03_formula_sheet.md` に“最小枚数”で集約（増やしすぎない）
- ノートは Markdown を基本、可視化や手計算検証だけ Notebook

## 参考（自分用）
- `docs/references.md` にリンク集を追記
- `docs/syllabus/coverage.md` で進捗管理
