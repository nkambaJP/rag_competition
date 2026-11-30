# LLM講座2 2026 最終課題コンペ: 検索・推論コードと学習用コード

松尾・岩澤研究室「LLM講座2 2026」最終課題(Wikipedia RAG コンペ)で、最終の提出(run056、スコア 0.74585)に使ったコードです。

- 検索・推論コード: `notebooks/` と `src/retrieve_nav4.py`
- 学習用コード: `src/` の学習・データ作り・重みの平均のコード
- 質問データ、提出ファイル、学習データの本体は入れていません

すべて Google Colab 上で実行しました。`src/` の各ファイルは、冒頭のコメントに使い方(どの notebook のどのセルに貼るか)を書いてあり、「ここから」〜「ここまで」を Colab のセルに貼って実行する形です。

## 1. 検索・推論コード

`notebooks/run056_stripped.ipynb` が、最終の提出に使った notebook です(配布の `rag_baseline.ipynb` に下の変更を加えたもの。出力は消してあります)。

| セル | 配布 notebook からの変更 |
|---|---|
| `[step1.1 config]` | `RETRIEVERS = ["bm25", "ruri", "bge"]`、`USE_RERANKER = True`、`RERANKER_NAME = "bge"`、`RERANKER_CONFIGS["bge"]["max_length"] = 1024`、`RERANK_CANDIDATES = 100`、`CONTEXT_TOP_K = 7`。`RERANKER_CONFIGS` に追加学習したリランカー `"bge_ft005"` を追加 |
| `[step5.1 pipeline]` | `retrieve()` を `src/retrieve_nav4.py` に置き換え。ファイルの値から `NAV_ALT = True`、`NAV_LAYOUT = "LBBB"`、`NAV_QTITLE_LAYOUT = "LBB"` に変更。戻り値の形式は配布のまま |
| `[step7.1 generation-config]` | `GENERATOR` の `model` と `revision` を追加学習したモデル(gen025)に変更。生成パラメータを短い回答向けに変更(temperature 0.1、max_new_tokens 128 など)。`answer_prompt()` を `src/answer_prompt_run003.py` に置き換え |
| `[step7.2 generator]`、`[step8.1 generation]` | 変更なし |

notebook が保存した設定は `configs/run056/`(`retrieval_config.json`、`generation_config.json`)にあります。実行時間は Colab の T4 で 63 分でした。

検索の流れ(`src/retrieve_nav4.py`):

1. BM25、ruri-v3-310m、bge-m3 から各 100 件を取り、RRF でまとめて、bge-reranker-v2-m3 で並べ直す
2. 上位 2 件の資料を質問につないで BM25 で検索し、候補を足して、元の質問でリランクする
3. 追加学習した Qwen3.5-0.8B(nav001)に、質問と上位 3 件の資料から「次に調べる記事の名前」を書かせる。その記事のチャンクを配布チャンクから読み、配布のリランカーの点と ft005 の点の和で順位を付ける
4. 書かれた記事のチャンク、質問文に題名が出てくる記事のチャンク、1 回目の順位の上位から、資料 7 件を組み立てる
5. nav001 を解放してから、配布の推論コードで回答を生成する(1 問につき 1 回)

## 2. 追加学習したモデルと学習用コード

| モデル | 役割 | 元のモデル | データ作り | 学習 |
|---|---|---|---|---|
| [gen025](https://huggingface.co/Ch1c4g0/qwen3.5-0.8b-llmcourse2026-gen025) | 回答(最終) | gen022、gen023、gen020 | なし | `gen_merge25.py`(重みの平均。0.375 : 0.375 : 0.25。学習はしない) |
| [gen023](https://huggingface.co/Ch1c4g0/qwen3.5-0.8b-llmcourse2026-gen023) | 平均の材料 | Qwen/Qwen3.5-0.8B | `gen_sft_data23.py` | `gen_sft_train.py` |
| [gen022](https://huggingface.co/Ch1c4g0/qwen3.5-0.8b-llmcourse2026-gen022) | 平均の材料 | gen015 | `gen_sft_data22.py`(問いの一覧は `gen_sft_data21.py` のもの) | `gen_sft_train.py` |
| [gen020](https://huggingface.co/Ch1c4g0/qwen3.5-0.8b-llmcourse2026-gen020) | 平均の材料 | Qwen/Qwen3.5-0.8B | `gen_sft_data20.py` | `gen_sft_train.py` |
| [gen015](https://huggingface.co/Ch1c4g0/qwen3.5-0.8b-llmcourse2026-gen015) | gen022 の元 | Qwen/Qwen3.5-0.8B | `gen_sft_data5.py` → `gen_sft_data9.py` → `gen_sft_data15.py` | `gen_sft_train.py` |
| [nav001](https://huggingface.co/Ch1c4g0/qwen3.5-0.8b-llmcourse2026-nav001) | 記事名を書く | Qwen/Qwen3.5-0.8B | `nav_data1.py` | `gen_sft_train.py`(`TASK = "title"`) |
| [ft005](https://huggingface.co/Ch1c4g0/bge-reranker-v2-m3-llmcourse2026-ft005) | リランカー | BAAI/bge-reranker-v2-m3 | `reranker_ft005_data.py` | `reranker_ft_train.py` |

Hugging Face へのアップロードとモデルカードの作成は `gen_hf_upload.py` と `reranker_hf_upload.py` です。

### 学習データに資料を付けた検索

回答モデルの学習データは、問いを提出用と同じ形の検索にかけて、返ってきた資料を入力にしています。データ作りのコードは、notebook の `retrieve()` を次のファイルに置き換えた状態で実行します。

| データ | 検索のコード | 資料の数 |
|---|---|---|
| gen015 のデータ | `retrieve_run025.py` | 5 件 |
| gen020、nav001 のデータ | `retrieve_run033.py` | 5 件(nav001 は上位 3 件を読ませる) |
| gen022、gen023 のデータ | `retrieve_nav4.py`(最終の検索) | 7 件まで |

### 学習の設定

`gen_sft_train.py` の定数は、モデルごとに次の値にして実行しました。ほかはファイルの値のままです(LoRA r 16、alpha 32、dropout 0.05、8 例ごとに更新、入力 4,096 トークンまで、seed 42)。

| モデル | `DATA_DIR` の末尾 | `BASE_MODEL` | `LEARNING_RATE` | `EPOCHS` | `TASK` |
|---|---|---|---|---|---|
| gen015 | `data_gen015_r25` | `Qwen/Qwen3.5-0.8B` | 1e-4 | 3 | `"answer"` |
| gen020 | `data_gen020_r33` | `Qwen/Qwen3.5-0.8B` | 1e-4 | 3 | `"answer"` |
| gen022 | `data_gen022_k7` | gen015(revision `35bcd33645e322ca450d2dd7ecd95557737527dc`) | 5e-5 | 2 | `"answer"` |
| gen023 | `data_gen023_k7` | `Qwen/Qwen3.5-0.8B` | 1e-4 | 3 | `"answer"` |
| nav001 | `data_nav001` | `Qwen/Qwen3.5-0.8B` | 1e-4 | 2 | `"title"` |

ft005 の学習の設定と経過は `configs/ft005/train_log.json` にあります(学習率 1e-5、2 エポック、1 エポック後の重みを使用)。

## 3. 学習データの出典

| データ | 出典 | ライセンス |
|---|---|---|
| JEMHopQA(train、ver1.2) | [aiishii/JEMHopQA](https://github.com/aiishii/JEMHopQA) | CC BY-SA 4.0 |
| JSQuAD(train、v1.3。JGLUE の一部) | [yahoojapan/JGLUE](https://github.com/yahoojapan/JGLUE) | CC BY-SA 4.0 |
| auto-wiki-qa | [cl-nagoya/auto-wiki-qa](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) | CC BY-SA 4.0 |
| 日本語 Wikipedia のチャンク(コンペの配布データ) | [bumbuboon/llm-course-final-2026](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026) | CC BY-SA 4.0 |

問いと答えを LLM に作らせることはしていません。2 段の問いは、auto-wiki-qa の 2 つの問いを文字列の規則でつないで作りました(`gen_sft_data9.py`、`gen_sft_data15.py`)。データの選別と加工は、すべてプログラムの規則で行っています。

## 4. 補足

- コードのコメントに出てくる `src/nav_lab*_cells.py` などのファイルは、開発中の確認用のコードで、このリポジトリには入れていません。
- `gen_sft_data21.py` は、提出に使わなかったモデル(gen021)のデータ作りのコードです。`gen_sft_data22.py` が、このコードが保存した問いの一覧を読むので入れています。
- コードの作成とレビューにはコーディングエージェント(Claude Code)を使いました。Colab での実行は、すべて本人が行っています。
