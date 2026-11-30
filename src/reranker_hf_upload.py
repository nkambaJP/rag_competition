# =====================================================================
# 学習したリランカー(ft001、ft004、ft005)を Hugging Face にアップロードする(Google Colab で実行。GPU は不要)
# ---------------------------------------------------------------------
# 使い方(src/gen_hf_upload.py と同じ流れ):
#  0. 準備(済み): Colab のシークレットに、write 権限のトークンを名前 HF_TOKEN で登録してある(トークンをセルに書かない)
#  1. 新しい notebook を **CPU** ランタイムで開く。
#  2. 下の「ここから」〜「ここまで」を 1 つのセルに貼り、FT_RUN と HF_REPO を書き換えて実行する。
#  3. 最後に出る [ft-upload] の行(リポジトリ名と revision)を Claude Code に伝える。
#     「Drive と一致 True」を確かめたあとなら、Drive の FT_DIR/<FT_RUN> は消してよい(HF に同じものがある)。
#
# 中身:
#  - FT_DIR/<FT_RUN> のファイル(config、重み、トークナイザ、train_log.json)を、そのままアップロードする
#  - README(ベースモデルと学習データの出典・ライセンス・改変の有無)を付ける
#  - アップロード後、HF 上の重みのファイルの SHA-256 とサイズが Drive のファイルと一致するか確かめる
#
# 規約との関係:
#  - 開発モデルの条件(規約 6.1): HF にアップロードし、公開できること、結果発表まで保存すること、
#    最終課題の終了後は更新しないこと。提出に使ったモデルはすべて対象(公開 Q&A 11/07「開発したモデルは全て提出」)。
#    ft001 は run010(2026/11/07 の提出)で使った。ft005 は run045(記事の中のチャンクの並べ方)で使う。締切は 2026/11/30 17:00
#  - README に、ベースモデルと学習データの作成者・出典・ライセンス・改変の有無を書く(CC BY-SA 4.0 の帰属表示)
# =====================================================================

# ---- ここから ----

import hashlib, io, json, os

from google.colab import drive, userdata
from huggingface_hub import HfApi

drive.mount("/content/drive")

FT_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_ft"
FT_RUN = "ft005"
HF_REPO = "YOUR_HF_USERNAME/bge-reranker-v2-m3-llmcourse2026-ft005"   # ← 自分のユーザー名に書き換える(FT_RUN を変えたら末尾も変える)
PRIVATE = False           # 公開(生成モデルと同じ扱い。notebook がトークンなしで読める)

CC = "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)"
JEMHOP_ROW = ("| JEMHopQA(train、ver1.2) | Ai Ishii ほか。[aiishii/JEMHopQA](https://github.com/aiishii/JEMHopQA) | " + CC + " | "
              "質問と、導出(主語・値)を使用。配布チャンクを検索し、根拠の記事のチャンクで値を含むものを正例、"
              "検索の上位で根拠の記事でなく値も含まないものを負例にした(Modified: filtered and reformatted for training) |\n")
JSQUAD_ROW = ("| JSQuAD(train、v1.3。JGLUE の一部) | Kentaro Kurihara ほか(早稲田大学、ヤフー株式会社)。"
              "[yahoojapan/JGLUE](https://github.com/yahoojapan/JGLUE) | " + CC + " | "
              "無作為に選んだ質問と解答を使用。JEMHopQA と同じ処理(Modified: filtered and reformatted for training) |\n")
NIILC_ROW = ("| NIILC(NIILC-ECQA2015 の dev) | [mynlp/niilc-qa](https://github.com/mynlp/niilc-qa) | " + CC + " | "
             "dev の質問と解答を使用。配布チャンクを検索し、解答の文字列を含む最上位のチャンクを正例、"
             "含まない上位のチャンクを負例にした(Modified: filtered and reformatted for training) |\n")
AUTOWIKI_ROW = ("| auto-wiki-qa(revision `672dd0d496352282b4064e944a16e00315b796a8`) | Hayato Tsukagoshi、Ryohei Sasano(名古屋大学)。"
                "[cl-nagoya/auto-wiki-qa](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) | " + CC + " | "
                "配布チャンクにある記事で解答が 2〜20 文字の問いから、1 記事 1 問で無作為に 10,000 問を選んだ。配布チャンクを検索し、"
                "問いを作った記事のチャンクで解答を含む最上位のものを正例、別の記事で解答を含まない上位のチャンクを負例にした"
                "(Modified: filtered and reformatted for training) |\n")
# ft005(2026/11/25): 2 つの記事をたどる問いで、「次に調べる記事」の中のチャンクを並べる学習(src/reranker_ft005_data.py)
JEMHOP_ROW_5 = ("| JEMHopQA(train、ver1.2) | Ai Ishii ほか。[aiishii/JEMHopQA](https://github.com/aiishii/JEMHopQA) | " + CC + " | "
                "質問と、導出(主語・値)を使用。導出の主語のうち質問文に出てこない最初のものを「次に調べる記事」とし、その記事の配布チャンクのうち、"
                "導出の値が本文に出てくるものを正例、同じ記事のほかのチャンクを負例にした(Modified: filtered and reformatted for training) |\n")
AUTOWIKI_ROW_5 = ("| auto-wiki-qa(revision `672dd0d496352282b4064e944a16e00315b796a8`) | Hayato Tsukagoshi、Ryohei Sasano(名古屋大学)。"
                  "[cl-nagoya/auto-wiki-qa](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) | " + CC + " | "
                  "配布チャンクにある記事の問いから、問い 1 の解答が問い 2 の記事名と同じ文字列になる組を選び、問い 2 の文の記事名を問い 1 の文の一部に置き換えて、"
                  "2 つの記事をたどる問いにした(文字列の規則だけ)。問い 2 の記事の配布チャンクのうち、解答の文字列が題名か本文に出てくるものを正例、"
                  "同じ記事のほかのチャンクを負例にした(Modified: combined, filtered and reformatted for training) |\n")
HOW_RANK = "正例と負例は、文字列の一致と検索の順位だけで機械的に決めています。"
HOW_FT005 = ("正例と負例は、文字列の一致、質問文との文字の重なりの大きさ、種を固定した乱数だけで機械的に決めています"
             "(正例が 5 件より多い問いは使わず、負例は 1 問につき 41 件まで)。")
# FT_RUN → (学習データの表の行, train_log.json の data_dir の末尾, 正例・負例の決め方の説明)
# (ft001 の train_log.json には data_dir の項目がないので、確かめない)
DATA_SPEC = {"ft001": (JEMHOP_ROW + JSQUAD_ROW, None, HOW_RANK),
             "ft004": (NIILC_ROW + AUTOWIKI_ROW, "data_ft004", HOW_RANK),
             "ft005": (AUTOWIKI_ROW_5 + JEMHOP_ROW_5, "data_ft005", HOW_FT005)}

assert not HF_REPO.startswith("YOUR_HF_USERNAME/"), "HF_REPO を自分のユーザー名に書き換える"
assert HF_REPO.endswith(FT_RUN), "HF_REPO の末尾が FT_RUN と違う"
data_rows, data_dir_tail, data_how = DATA_SPEC[FT_RUN]
src = os.path.join(FT_DIR, FT_RUN)
with open(os.path.join(src, "train_log.json"), encoding="utf-8") as f:
    log = json.load(f)
p = log["params"]
assert log.get("saved_epoch") is not None, "train_log.json に保存した epoch がない(学習前の MRR を超えず、モデルを保存していない run)"
assert data_dir_tail is None or str(p.get("data_dir")).rstrip("/").endswith(data_dir_tail),     "train_log.json の学習データが FT_RUN と合わない: %s" % p.get("data_dir")
weights = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
assert weights, "重みのファイル(.safetensors)がない"
print("[ft-upload] アップロードするフォルダ:", src, "/ 重み:", weights)

README = """---
license: apache-2.0
base_model: BAAI/bge-reranker-v2-m3
language:
- ja
tags:
- reranker
- rag
---

# %(repo)s

松尾・岩澤研究室「LLM講座2 2026」最終課題(Wikipedia RAG コンペ)の検索用に、
BAAI/bge-reranker-v2-m3 を追加学習したリランカーです。

## ベースモデル

- [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)(revision `%(base_revision)s`)
- 作成者: BAAI。ライセンス: Apache License 2.0

## 改変の内容

- 全層を追加学習した(%(epochs)s エポック、学習率 %(lr)s、入力長 %(max_length)s、質問 1 件につき正例 1 件と負例 %(n_neg)s 件、
  正例が 1 位になるように交差エントロピーを最小化。学習 %(n_train)s 件)。このリポジトリの重みは %(saved)s エポック後のもの
  (確認用のデータでの MRR が最も高かったエポック)
- モデルの構造、config、トークナイザは元のモデルと同じ

## 学習データ

| データ | 作成者・出典 | ライセンス | 改変 |
|---|---|---|---|
%(data_rows)s| 日本語 Wikipedia のチャンク(コンペの配布データ [bumbuboon/llm-course-final-2026](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026)) | Wikipedia の執筆者。[日本語版ウィキペディア](https://ja.wikipedia.org/) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 正例・負例の文書として、タイトルと本文をそのまま使用 |

学習データの作成と学習は、すべて Google Colab 上で行いました。%(data_how)s
外部の API や他の LLM は使っていません。
""" % {"repo": HF_REPO, "base_revision": p.get("base_revision"), "epochs": p.get("epochs"), "lr": p.get("learning_rate"),
       "max_length": p.get("max_length"), "n_neg": p.get("n_neg_per_step"), "n_train": p.get("n_train_examples"),
       "data_rows": data_rows, "data_how": data_how, "saved": log.get("saved_epoch")}

api = HfApi(token=userdata.get("HF_TOKEN"))
api.create_repo(HF_REPO, repo_type="model", private=PRIVATE, exist_ok=True)
api.upload_folder(repo_id=HF_REPO, folder_path=src, ignore_patterns=["README.md"],
                  commit_message="Upload %s (fine-tuned bge-reranker-v2-m3)" % FT_RUN)
commit = api.upload_file(repo_id=HF_REPO, path_or_fileobj=io.BytesIO(README.encode("utf-8")), path_in_repo="README.md",
                         commit_message="Add model card")
revision = commit.oid

# HF 上の重みが Drive のファイルと同じか確かめる
info = api.model_info(HF_REPO, revision=revision, files_metadata=True)
remote = {s.rfilename: s for s in info.siblings}
for f in weights:
    h = hashlib.sha256()
    with open(os.path.join(src, f), "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    r = remote[f]
    same = r.lfs is not None and r.lfs.sha256 == h.hexdigest() and r.size == os.path.getsize(os.path.join(src, f))
    print("[ft-upload] %s: %.1f MB、Drive と一致 %s" % (f, os.path.getsize(os.path.join(src, f)) / 1e6, same))
    assert same, "HF 上の重みが Drive のファイルと一致しない"
print("[ft-upload] ファイル:", sorted(remote))
print("[ft-upload] 完了: model = %r、revision = %r、private = %s" % (HF_REPO, revision, PRIVATE))

# ---- ここまで ----
