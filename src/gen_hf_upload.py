# =====================================================================
# 学習した生成モデル(gen001 など)を Hugging Face にアップロードする(Google Colab で実行。GPU は不要)
# ---------------------------------------------------------------------
# 使い方:
#  0. 準備(初回だけ、本人が行う):
#     - Hugging Face で write 権限のアクセストークンを作る
#     - Colab の左の鍵のアイコン(シークレット)に、名前 HF_TOKEN で登録し、「ノートブックからのアクセス」をオンにする
#       (トークンをセルに書かない)
#  1. 新しい notebook を **CPU** ランタイムで開く(「ランタイムのタイプを変更」→ CPU)。
#  2. 下の「ここから」〜「ここまで」を 1 つのセルに貼り、HF_REPO を自分のユーザー名に書き換えて実行する。
#  3. 最後に出る [gen-upload] の行(リポジトリ名と revision)を Claude Code に伝える。
#     本番の notebook の [step7.1] の GENERATOR に、"model": HF_REPO、"revision": 表示された revision を書く。
#
# 中身:
#  - FT_DIR/<FT_RUN> のファイルを、そのままアップロードする(元のモデルの README.md だけは除き、下の README に替える)
#  - アップロード後、HF 上の重みのファイルの SHA-256 とサイズが Drive のファイルと一致するか確かめる
#  - 提出の notebook で使う revision(コミットのハッシュ)を表示する
#
# 公開・非公開:
#  - 規約上はどちらでもよい。ただし非公開にすると、本番の notebook の vLLM が重みを取得するときにトークンが要る。
#    vLLM は重みを別のプロセスで読み込むので、Colab のシークレットのトークンがそのプロセスに渡るかは確かめていない。
#    渡らないと [step7.2](編集不可)で止まるので、既定は公開(PRIVATE = False)にしている
#  - 一度アップロードした revision は、結果発表まで消さない・上書きしない
#
# 規約との関係:
#  - 開発モデルの条件(規約 6.1): HF にアップロードし、公開できること(公開・非公開は任意。要請があれば速やかに公開)、
#    結果発表まで保存すること、最終課題の終了後は更新しないこと
#  - README に、ベースモデルと学習データの作成者・出典・ライセンス・改変の有無を書く(CC BY-SA 4.0 の帰属表示)
# =====================================================================

# ---- ここから ----

import hashlib, io, json, os

from google.colab import drive, userdata
from huggingface_hub import HfApi

drive.mount("/content/drive")

FT_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_ft"
FT_RUN = "gen025"
HF_REPO = "YOUR_HF_USERNAME/qwen3.5-0.8b-llmcourse2026-gen025"   # ← 自分のユーザー名に書き換える
PRIVATE = False           # 非公開にするなら True(冒頭の「公開・非公開」の注意を参照)
# 学習データの作り方(README に書く)。FT_RUN → (JSQuAD train から選んだ質問の数, 入力した資料の数, 足したデータの表の行)
NIILC_ROW = ("| NIILC(NIILC-ECQA2015 の dev) | [mynlp/niilc-qa](https://github.com/mynlp/niilc-qa) | "
             "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | "
             "dev の 800 問を使用。JEMHopQA と同じ処理(Modified: filtered and reformatted for training) |\n")
AUTOWIKI_ROW = ("| auto-wiki-qa(revision `672dd0d496352282b4064e944a16e00315b796a8`) | Hayato Tsukagoshi、Ryohei Sasano(名古屋大学)。"
                "[cl-nagoya/auto-wiki-qa](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) | "
                "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | "
                "配布チャンクにある記事で解答が 2〜20 文字の問いから、1 記事 1 問で無作為に 1,500 問を選び、JEMHopQA と同じ処理"
                "(Modified: filtered and reformatted for training) |\n")
# gen012(2026/11/19): auto-wiki-qa 10,000 問を検索にかけ、資料 5 件に正解のチャンクがある問いから使う(src/gen_sft_data12.py、gen_sft_data12b.py)
AUTOWIKI_ROW_12 = ("| auto-wiki-qa(revision `672dd0d496352282b4064e944a16e00315b796a8`) | Hayato Tsukagoshi、Ryohei Sasano(名古屋大学)。"
                   "[cl-nagoya/auto-wiki-qa](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) | "
                   "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | "
                   "配布チャンクにある記事で、解答が 2〜20 文字、解答が質問文に含まれない問いから、1 記事 1 問で無作為に 10,000 問を選んだ。"
                   "検索した資料 5 件に、問いを作った記事のチャンクで解答を含むものがある問いだけを残し、そのチャンクが 1 番目にある例を無作為に間引いて "
                   "4,236 問を使用(Modified: filtered and reformatted for training)。なお JEMHopQA と JSQuAD の学習例は 3 回くり返して入れている |\n")
# gen014(2026/11/21): auto-wiki-qa の 2 つの問いを規則でつないだ 2 段の問い(src/gen_sft_data9.py)
AUTOWIKI_CONCAT_ROW = ("| auto-wiki-qa(revision `672dd0d496352282b4064e944a16e00315b796a8`) | Hayato Tsukagoshi、Ryohei Sasano(名古屋大学)。"
                       "[cl-nagoya/auto-wiki-qa](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) | "
                       "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | "
                       "配布チャンクにある記事の問いから、問い 1 の解答が問い 2 の記事名と同じ文字列になる組を選び、問い 2 の文の記事名を"
                       "問い 1 の文の一部に置き換えて、2 つの記事をたどる問いにした(文字列の規則だけ。894 問)。JEMHopQA と同じ処理"
                       "(Modified: combined, filtered and reformatted for training) |\n")
# gen015(2026/11/21): つないだ問いを増やした(src/gen_sft_data15.py。規則は同じで、1 つの問いを使う回数を増やした)
AUTOWIKI_CONCAT_ROW_15 = AUTOWIKI_CONCAT_ROW.replace(
    "(文字列の規則だけ。894 問)", "(文字列の規則だけ。1 つの記事を 1 回だけ使う組み合わせで 894 問、"
    "1 つの問い 1 を 2 回まで・1 つの問い 2 の記事を 5 回まで使う組み合わせで 816 問、合わせて 1,710 問)")
assert AUTOWIKI_CONCAT_ROW_15 != AUTOWIKI_CONCAT_ROW, "gen015 の README の行を作れていない"
# gen016(2026/11/22): 検索が解答のチャンクを取れなかったつないだ問いにも、解答を含むチャンクを資料に入れて使う(src/gen_sft_data16.py)
AUTOWIKI_CONCAT_ROW_16 = AUTOWIKI_CONCAT_ROW_15.replace(
    "JEMHopQA と同じ処理", "検索した資料 5 件に、問い 2 の記事のチャンクで解答を含むものがある問い(735 問)は JEMHopQA と同じ処理。"
    "ない問いのうち 910 問は、配布チャンクの問い 2 の記事から解答の文字列を含むチャンクを 1 つ選び"
    "(複数あれば BAAI/bge-reranker-v2-m3 の点が最も高いもの)、検索した資料の 1 件と取り替えて使用")
assert AUTOWIKI_CONCAT_ROW_16 != AUTOWIKI_CONCAT_ROW_15, "gen016 の README の行を作れていない"
# gen019(2026/11/22): gen015 と同じデータで、学習例の資料の並びを乱数で入れ替えた(src/gen_sft_data19.py)
AUTOWIKI_CONCAT_ROW_19 = AUTOWIKI_CONCAT_ROW_15.replace(
    "(Modified: combined, filtered and reformatted for training)",
    "。なお、すべての学習例(JEMHopQA、JSQuAD を含む)で、資料 5 件の並びを固定の種の乱数で入れ替えている"
    "(Modified: combined, filtered, shuffled and reformatted for training)")
assert AUTOWIKI_CONCAT_ROW_19 != AUTOWIKI_CONCAT_ROW_15, "gen019 の README の行を作れていない"
# gen021(2026/11/27): gen015 から続けて学習した。gen015 の学習に使わなかった問いを run045 の検索にかけて足した(src/gen_sft_data21.py)
AUTOWIKI_CONCAT_ROW_21 = AUTOWIKI_CONCAT_ROW_15.replace(
    "(Modified: combined, filtered and reformatted for training)",
    "。このモデルの追加学習では、元にしたモデル(gen015)の学習例から無作為に 700 例と、gen015 の学習に使わなかった問い(つないだ問いと JEMHopQA)を"
    "新しい検索にかけて、資料 5 件に解答のチャンクがあった問いを使用(Modified: combined, filtered and reformatted for training)")
assert AUTOWIKI_CONCAT_ROW_21 != AUTOWIKI_CONCAT_ROW_15, "gen021 の README の行を作れていない"
# gen022(2026/11/28): gen015 から続けて学習した。gen021 と同じ問いを run050 の検索(資料 7 件)にかけて足した(src/gen_sft_data22.py)
AUTOWIKI_CONCAT_ROW_22 = AUTOWIKI_CONCAT_ROW_15.replace(
    "(Modified: combined, filtered and reformatted for training)",
    "。このモデルの追加学習では、元にしたモデル(gen015)の学習例から無作為に 700 例(資料は 5 件のまま)と、gen015 の学習に使わなかった問い(つないだ問いと JEMHopQA)を"
    "新しい検索にかけて、資料 7 件までに解答のチャンクがあった問いを使用(Modified: combined, filtered and reformatted for training)")
assert AUTOWIKI_CONCAT_ROW_22 != AUTOWIKI_CONCAT_ROW_15, "gen022 の README の行を作れていない"
# gen023(2026/11/28): 元の Qwen/Qwen3.5-0.8B から学習し直した。gen015 の学習データの問いと、gen022 で足した問いを、run050 の検索(資料 7 件)にかけた(src/gen_sft_data23.py)
AUTOWIKI_CONCAT_ROW_23 = AUTOWIKI_CONCAT_ROW_15.replace(
    "(Modified: combined, filtered and reformatted for training)",
    "。このモデルでは、すべての学習例(JEMHopQA、JSQuAD を含む)の資料を新しい検索で付け直し、資料 7 件までに解答のチャンクがあった問いを使用"
    "(Modified: combined, filtered and reformatted for training)")
assert AUTOWIKI_CONCAT_ROW_23 != AUTOWIKI_CONCAT_ROW_15, "gen023 の README の行を作れていない"
# gen024(2026/11/29): gen022 と gen023 の重みを平均した(src/gen_merge24.py)。学習はしていない。学習データは 2 つのモデルのもの
AUTOWIKI_CONCAT_ROW_24 = AUTOWIKI_CONCAT_ROW_15.replace(
    "(Modified: combined, filtered and reformatted for training)",
    "。元にした 2 つのモデルの学習では、検索した資料(5 件、または 7 件まで)に解答のチャンクがあった問いを使用。"
    "問いの選び方は、それぞれのモデルカードを参照(Modified: combined, filtered and reformatted for training)")
assert AUTOWIKI_CONCAT_ROW_24 != AUTOWIKI_CONCAT_ROW_15, "gen024 の README の行を作れていない"
# gen025(2026/11/29): gen022、gen023、gen020 の重みを平均した(src/gen_merge25.py)。学習はしていない。学習データは 3 つのモデルのもの
AUTOWIKI_CONCAT_ROW_25 = AUTOWIKI_CONCAT_ROW_24.replace("元にした 2 つのモデルの学習では", "元にした 3 つのモデルの学習では")
assert AUTOWIKI_CONCAT_ROW_25 != AUTOWIKI_CONCAT_ROW_24, "gen025 の README の行を作れていない"
DATA_SPEC = {"gen001": (1000, 3, ""), "gen002": (3000, 3, ""), "gen003": (3000, 5, ""),
             "gen004": (1000, 3, NIILC_ROW + AUTOWIKI_ROW), "gen005": (1000, 5, ""), "gen006": (1000, 5, ""), "gen007": (1000, 5, ""),
             "gen008": (1000, 5, ""), "gen012": (1000, 5, NIILC_ROW + AUTOWIKI_ROW_12),
             "gen013": (1000, 5, ""), "gen014": (1000, 5, AUTOWIKI_CONCAT_ROW), "gen015": (1000, 5, AUTOWIKI_CONCAT_ROW_15),
             "gen016": (1000, 5, AUTOWIKI_CONCAT_ROW_16), "gen018": (1000, 5, AUTOWIKI_CONCAT_ROW_16),
             "gen019": (1000, 5, AUTOWIKI_CONCAT_ROW_19),
             "gen020": (1000, 5, AUTOWIKI_CONCAT_ROW_15), "gen021": (1000, 5, AUTOWIKI_CONCAT_ROW_21),
             "gen022": (1000, 7, AUTOWIKI_CONCAT_ROW_22), "gen023": (1000, 7, AUTOWIKI_CONCAT_ROW_23),
             "gen024": (1000, 7, AUTOWIKI_CONCAT_ROW_24),      # gen024 は gen022 と gen023 の重みの平均(学習なし)
             "gen025": (1000, 7, AUTOWIKI_CONCAT_ROW_25),      # gen025 は gen022、gen023、gen020 の重みの平均(学習なし)
             "nav001": (0, 3, "")}   # nav001 は検索の段階で使う「次に調べる記事の名前を書く」モデル。README は下の README_TITLE を使う   # gen020 は gen015 と同じ問いに、run033 の検索(src/retrieve_run033.py)で資料を付け直したデータ
# 学習データのフォルダ名が "data_" + FT_RUN と違うモデル(gen008 は data_gen005 をエポック数 3 で学習したもの。
# gen013 / gen014 は、run030 の検索(src/retrieve_run025.py)で資料を付け直したデータ)
DATA_DIR_NAME = {"gen008": "data_gen005", "gen013": "data_gen005_r25", "gen014": "data_gen009_r25", "gen015": "data_gen015_r25",
                 "gen016": "data_gen016_r25", "gen018": "data_gen016_r25", "gen019": "data_gen019_r25", "gen020": "data_gen020_r33", "gen021": "data_gen021_bge", "gen022": "data_gen022_k7", "gen023": "data_gen023_k7",
                 "gen024": "data_gen023_k7", "gen025": "data_gen023_k7"}   # gen024 の train_log.json の params は gen023 の写し(src/gen_merge24.py)   # gen018 は gen016 と同じデータをエポック数 2 で学習したもの

assert not HF_REPO.startswith("YOUR_HF_USERNAME/"), "HF_REPO を自分のユーザー名に書き換える"
assert HF_REPO.endswith(FT_RUN), "HF_REPO の末尾が FT_RUN と違う"
n_jsquad, n_contexts, extra_rows = DATA_SPEC[FT_RUN]
src = os.path.join(FT_DIR, FT_RUN)
with open(os.path.join(src, "train_log.json"), encoding="utf-8") as f:
    log = json.load(f)
p = log["params"]
assert not p["smoke_test"], "試運転のモデルはアップロードしない"
weights = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
assert weights, "重みのファイル(.safetensors)がない"
print("[gen-upload] アップロードするフォルダ:", src, "/ 重み:", weights)

README = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
language:
- ja
tags:
- rag
- question-answering
---

# %(repo)s

松尾・岩澤研究室「LLM講座2 2026」最終課題(Wikipedia RAG コンペ)の回答生成用に、
Qwen/Qwen3.5-0.8B を LoRA で追加学習し、元の重みに統合したモデルです。

## ベースモデル

- [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)(revision `%(base_revision)s`)
- 作成者: Qwen チーム(Alibaba Cloud)。ライセンス: Apache License 2.0(同梱の LICENSE)

## 改変の内容

- LoRA(r=%(r)d、alpha=%(alpha)d、dropout=%(dropout)s)を言語モデルの各層の線形層(%(targets)s)に付けて %(epochs)d エポック学習し、
  学習後に「元の重み + LoRA の差分」として元のモデルのファイルに書き戻した
- モデルの構造、config、トークナイザ、chat template、重みの名前・形・型は元のモデルと同じ
- 学習の内容: 質問と検索した資料 %(n_contexts)d 件を入力し、`%(output_format)s` の JSON を出力する(学習 %(n_train)d 件)

## 学習データ

| データ | 作成者・出典 | ライセンス | 改変 |
|---|---|---|---|
| JEMHopQA(train、ver1.2) | Ai Ishii ほか。[aiishii/JEMHopQA](https://github.com/aiishii/JEMHopQA) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 質問と回答を使用。検索した資料を付け、資料に根拠がない質問を除き、上の JSON の形に変換 |
| JSQuAD(train、v1.3。JGLUE の一部) | Kentaro Kurihara ほか(早稲田大学、ヤフー株式会社)。[yahoojapan/JGLUE](https://github.com/yahoojapan/JGLUE) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 無作為に %(n_jsquad)s 問を選び、JEMHopQA と同じ処理 |
%(extra_rows)s| 日本語 Wikipedia のチャンク(コンペの配布データ [bumbuboon/llm-course-final-2026](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026)) | Wikipedia の執筆者。[日本語版ウィキペディア](https://ja.wikipedia.org/) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 検索結果として入力に含めた(本文は変更していない) |

学習データの作成と学習は、すべて Google Colab 上で行いました。外部の API や他の LLM は使っていません。
""" % {"repo": HF_REPO, "base_revision": p["base_revision"], "r": p["lora_r"], "alpha": p["lora_alpha"],
       "dropout": p["lora_dropout"], "targets": ", ".join(p["lora_targets"]), "epochs": p["epochs"], "n_train": p["n_train"],
       "n_jsquad": "{:,}".format(n_jsquad), "n_contexts": n_contexts, "extra_rows": extra_rows,
       "output_format": '{"evidence": 答えの根拠の書き出し, "answer": 回答, "chunk_id": 根拠の資料の番号}' if p.get("with_evidence")
                        else '{"answer": 回答, "chunk_id": 根拠の資料の番号}'}
if p.get("task") == "title":
    # 記事名を書く役(nav001 から。src/nav_data1.py、src/gen_sft_train.py の TASK = "title"、src/retrieve_nav.py)
    README = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
language:
- ja
tags:
- rag
- retrieval
---

# %(repo)s

松尾・岩澤研究室「LLM講座2 2026」最終課題(Wikipedia RAG コンペ)の検索の段階で使うために、
Qwen/Qwen3.5-0.8B を LoRA で追加学習し、元の重みに統合したモデルです。
質問と 1 回目の検索の資料を読み、「次に調べる Wikipedia の記事の名前」を 1 つ書きます。
出力は、配布チャンクのどの記事を資料に入れるかを選ぶことにだけ使います(回答の生成には別のモデルを使います)。

## ベースモデル

- [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)(revision `%(base_revision)s`)
- 作成者: Qwen チーム(Alibaba Cloud)。ライセンス: Apache License 2.0(同梱の LICENSE)

## 改変の内容

- LoRA(r=%(r)d、alpha=%(alpha)d、dropout=%(dropout)s)を言語モデルの各層の線形層(%(targets)s)に付けて %(epochs)d エポック学習し、
  学習後に「元の重み + LoRA の差分」として元のモデルのファイルに書き戻した
- モデルの構造、config、トークナイザ、chat template、重みの名前・形・型は元のモデルと同じ
- 学習の内容: 質問と検索した資料 %(n_contexts)d 件(元の質問でのリランクの上位)を入力し、次に調べる記事の名前だけを出力する(学習 %(n_train)d 件)

## 学習データ

| データ | 作成者・出典 | ライセンス | 改変 |
|---|---|---|---|
| JEMHopQA(train、ver1.2) | Ai Ishii ほか。[aiishii/JEMHopQA](https://github.com/aiishii/JEMHopQA) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 質問と derivations(たどった記事の記録)を使用。検索した資料を付け、derivations の主語のうち質問文に出てこない最初のものを「次に調べる記事」とした。その名前が資料 %(n_contexts)d 件に出てこない質問と、主語がすべて質問文に出てくる質問は除いた(Modified: filtered and reformatted for training) |
| auto-wiki-qa(revision `672dd0d496352282b4064e944a16e00315b796a8`) | Hayato Tsukagoshi、Ryohei Sasano(名古屋大学)。[cl-nagoya/auto-wiki-qa](https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 配布チャンクにある記事の問いから、問い 1 の解答が問い 2 の記事名と同じ文字列になる組を選び、問い 2 の文の記事名を問い 1 の文の一部に置き換えて、2 つの記事をたどる問いにした(文字列の規則だけ。1,710 問)。検索した資料を付け、問い 2 の記事を「次に調べる記事」とした。その名前が資料 %(n_contexts)d 件に出てこない問いは除いた(Modified: combined, filtered and reformatted for training) |
| 日本語 Wikipedia のチャンク(コンペの配布データ [bumbuboon/llm-course-final-2026](https://huggingface.co/datasets/bumbuboon/llm-course-final-2026)) | Wikipedia の執筆者。[日本語版ウィキペディア](https://ja.wikipedia.org/) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | 検索結果として入力に含めた(本文は変更していない) |

学習データの作成と学習は、すべて Google Colab 上で行いました。外部の API や他の LLM は使っていません。
""" % {"repo": HF_REPO, "base_revision": p["base_revision"], "r": p["lora_r"], "alpha": p["lora_alpha"],
       "dropout": p["lora_dropout"], "targets": ", ".join(p["lora_targets"]), "epochs": p["epochs"], "n_train": p["n_train"],
       "n_contexts": p.get("title_read_k") or n_contexts}
    assert (p.get("title_read_k") or n_contexts) == n_contexts, "読ませた資料の数が DATA_SPEC と合わない"
# 元にしたモデルが Qwen/Qwen3.5-0.8B そのものではないとき(gen021 = gen015 から続けて学習): README のベースモデルの欄に、その経緯を書く
QWEN_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
if p["base_model"] != "Qwen/Qwen3.5-0.8B":
    assert p["base_model"].split("/")[0] == HF_REPO.split("/")[0] and "qwen3.5-0.8b-llmcourse2026-gen" in p["base_model"], \
        "元にしたモデルが、自分の追加学習したモデルではない: %r。ここで止める" % p["base_model"]
    old_line = "- [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)(revision `%s`)\n" % p["base_revision"]
    assert README.count(old_line) == 1, "README のベースモデルの行が想定と違う"
    README = README.replace(old_line, (
        "- [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)(revision `%s`)\n"
        "- このモデルは、Qwen/Qwen3.5-0.8B を同じ方法で追加学習した [%s](https://huggingface.co/%s)(revision `%s`)を元に、"
        "さらに続けて追加学習したものです(学習率 %s)。元にしたモデルの学習データは、下の表と同じ出どころです\n")
        % (QWEN_REVISION, p["base_model"], p["base_model"], p["base_revision"], p["learning_rate"]))
# 自分で学習したモデルの重みを平均したモデル(gen024 = src/gen_merge24.py、gen025 = src/gen_merge25.py): README の前半を、平均の説明に替える。学習データの表はそのまま使う
COMMIT_NOTE = "Qwen3.5-0.8B + merged LoRA"
if p.get("merge_of"):
    merge_of, sources = p["merge_of"], log["sources"]
    assert len(merge_of) >= 2 and abs(sum(m["weight"] for m in merge_of) - 1.0) < 1e-6, "平均の記録が想定と違う"
    assert p["base_model"] == "Qwen/Qwen3.5-0.8B" and p["base_revision"] == QWEN_REVISION, "平均したモデルの元の記録が想定と違う"
    rows = ""
    for m in merge_of:
        assert m["model"].split("/")[0] == HF_REPO.split("/")[0] and "qwen3.5-0.8b-llmcourse2026-gen" in m["model"], \
            "平均の元にしたモデルが、自分の追加学習したモデルではない: %r。ここで止める" % m["model"]
        sp = sources[m["run"]]
        # 古い学習の記録には base_model / base_revision / learning_rate がないものがある(元は Qwen/Qwen3.5-0.8B。
        # 元の重みが同じことは、src/gen_merge25.py が「学習で置き換えた重み以外はすべて同じ」で確かめている)
        sp_base, sp_rev = sp.get("base_model", "Qwen/Qwen3.5-0.8B"), sp.get("base_revision", QWEN_REVISION)
        origin = ("Qwen/Qwen3.5-0.8B(revision `%s`)" % sp_rev if sp_base == "Qwen/Qwen3.5-0.8B"
                  else "[%s](https://huggingface.co/%s)(revision `%s`。Qwen/Qwen3.5-0.8B を同じ方法で追加学習したもの)"
                       % (sp_base, sp_base, sp_rev))
        sp_lr = "学習率 %s、" % sp["learning_rate"] if "learning_rate" in sp else ""
        rows += ("| [%s](https://huggingface.co/%s) | `%s` | %g | %s から LoRA で %d エポック(%s学習 %d 件) |\n"
                 % (m["model"], m["model"], m["revision"], m["weight"], origin, sp["epochs"], sp_lr, sp["n_train"]))
    data_head = "## 学習データ\n"
    assert README.count(data_head) == 1, "README の学習データの見出しが想定と違う"
    README = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-0.8B
language:
- ja
tags:
- rag
- question-answering
---

# %(repo)s

松尾・岩澤研究室「LLM講座2 2026」最終課題(Wikipedia RAG コンペ)の回答生成用のモデルです。
Qwen/Qwen3.5-0.8B を LoRA で追加学習して元の重みに統合した %(n)d つのモデル(すべてこのアカウントで学習したもの)の重みを、
平均して 1 つのモデルにしました。平均のあとに追加の学習はしていません。

## ベースモデル

- [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)(revision `%(base_revision)s`)
- 作成者: Qwen チーム(Alibaba Cloud)。ライセンス: Apache License 2.0(同梱の LICENSE)

## 元にした %(n)d つのモデル

| モデル | revision | 平均での割合 | 学習 |
|---|---|---|---|
%(rows)s
## 改変の内容

- %(n)d つのモデルの重みのうち、値が違うもの(%(n_avg)d 個。LoRA の差分を書き戻した線形層)を、上の表の割合で平均した(float32 で計算し、元の型に戻した)。
  それ以外の重みは %(n)d つのモデルで同じなので、そのまま使っている
- モデルの構造、config、トークナイザ、chat template、重みの名前・形・型は元のモデルと同じ
- 入出力: 質問と検索した資料(%(n_contexts)d 件まで)を入力し、`{"answer": 回答, "chunk_id": 根拠の資料の番号}` の JSON を出力する

下の表は、元にした %(n)d つのモデルの学習データです。

""" % {"repo": HF_REPO, "base_revision": QWEN_REVISION, "rows": rows, "n_avg": p["merge_n_averaged"], "n_contexts": n_contexts, "n": len(merge_of)} \
        + README[README.index(data_head):]
    COMMIT_NOTE = "average of %d fine-tuned Qwen3.5-0.8B models" % len(merge_of)
assert (p.get("task") == "title") == FT_RUN.startswith("nav"), "FT_RUN と train_log.json の task が合わない(nav… は記事名を書く役、gen… は回答を書く役)"
assert p["data_dir"].endswith(DATA_DIR_NAME.get(FT_RUN, "data_" + FT_RUN)), "train_log.json の学習データが FT_RUN と合わない"

api = HfApi(token=userdata.get("HF_TOKEN"))
api.create_repo(HF_REPO, repo_type="model", private=PRIVATE, exist_ok=True)
api.upload_folder(repo_id=HF_REPO, folder_path=src, ignore_patterns=["README.md"],
                  commit_message="Upload %s (%s)" % (FT_RUN, COMMIT_NOTE))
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
    print("[gen-upload] %s: %.1f MB、Drive と一致 %s" % (f, os.path.getsize(os.path.join(src, f)) / 1e6, same))
    assert same, "HF 上の重みが Drive のファイルと一致しない"
print("[gen-upload] ファイル:", sorted(remote))
print("[gen-upload] 完了: model = %r、revision = %r、private = %s" % (HF_REPO, revision, PRIVATE))

# ---- ここまで ----
