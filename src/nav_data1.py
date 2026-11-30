# =====================================================================
# nav001 の学習データの組み立て(Google Colab で実行すること。GPU は要らない)
# ---------------------------------------------------------------------
# 目的:
#  検索の段階で、追加学習した Qwen3.5-0.8B に「次に調べる記事の名前」を書かせる(記事名を書く役、nav001)。
#  その学習データを作る。入力は「質問 + 元の質問でのリランクの上位 3 件の資料」、出力は「次に調べる記事の名前」。
#  いまの検索(run033)は、1 位の資料の本文に題名がそのまま出てくる記事を、順位の高い順に 2 つまで取りにいく。
#  hop2-diag(つないだ問い 894 問)では、問い 2 の題名は上位 5 件の資料に 824 問で出てくるのに、資料 5 件に問い 2 の記事が
#  入るのは 612 問だった。題名が見えているのに記事を取れていない問いを、記事名を書く役で拾う。
#
# 作り方(すべてプログラムの規則。人は選ばない・書かない。LLM は使わない):
#  1. src/gen_sft_data20.py が保存した問いの一覧(rows.json)と検索結果(retrieved.jsonl)を読む。検索はやり直さない。
#  2. 問いごとに「次に調べる記事」を決める。
#       つないだ問い … 問い 2 の記事(gold_titles の 2 つ目)
#       JEMHopQA     … derivations の主語のうち、質問文に出てこない最初のもの(なければ、その問いは使わない。
#                       2 つの記事名が質問文に出てくる比較の問いは、ここで外れる)
#       JSQuAD       … 使わない(1 つの記事で答えられる問い)
#  3. その記事の名前(末尾の括弧は除く)が質問文に出てくる問いは使わない。
#  4. その記事の名前が、上位 3 件の資料(題名と本文)に出てこない問いは使わない(資料を読んでも書けないので)。
#  5. 出どころごとに、種を固定した乱数で並べ替えて、15% を確認用に分ける(確認用の問いは、検索の効果を測るのにも使う)。
#
# 使い方: 新しい notebook を作り、このファイルの「ここから」〜「ここまで」を 1 つのセルに貼って実行する。
#  ランタイムの種類は CPU でよい。src/gen_sft_data20.py(手順 X-1)が最後まで終わってから実行する。
#  [nav-data1] の行(件数だけ)を Claude Code に伝える。終わったらランタイムを削除する。
#  出力ファイルにはチャンクの本文と正解が入るので、Claude Code に見せない・リポジトリにコピーしない。
#
# 入力と出力:
#  入力  FT_DIR/data_gen020_raw_r33/rows.json、retrieved.jsonl(読むだけ)
#  出力  FT_DIR/data_nav001(train.jsonl、valid.jsonl)
#        各行: id、source、type、question、contexts(上位 5 件。学習では先頭の 3 件を読ませる)、answer(記事の名前)、answers
#  学習は src/gen_sft_train.py で行う(TASK = "title"、DATA_DIR = FT_DIR + "/data_nav001"、FT_RUN = "nav001")。
#
# 規約との関係:
#  - 使うデータは「使用可能データセット一覧」の JEMHopQA train と auto-wiki-qa(つないだ問い。作成済み)、配布チャンク。
#  - 追加学習した Qwen3.5-0.8B の派生モデルに、検索の段階で「次に調べる語」を作らせてよい(公開 Q&A 2026/11/15。strategy.md 9.9)。
#    検索用と回答用で別々の派生モデルを使ってよい。使ったモデルはすべて提出対象になる(nav001 も HF に上げる)。
#  - 加工は機械的な処理だけ(文字列の一致と、種を固定した乱数)。人手も LLM も使わない。
#  - 本番の質問は使わない(このセルは質問のファイルを読まない)。すべて Colab 上で行う。表示は件数だけ。
#
# 時間(見込み): 1〜2 分。
# =====================================================================

# ---- ここから([N1]) ----

import json, os, random, re, unicodedata
from google.colab import drive

drive.mount("/content/drive")

N1_FT_DIR = "/content/drive/MyDrive/LLM講座最終コンペ_ft"
N1_RAW = N1_FT_DIR + "/data_gen020_raw_r33"    # src/gen_sft_data20.py の出力(読むだけ)
N1_OUT = N1_FT_DIR + "/data_nav001"            # 出力
N1_SEED = 42
N1_READ_K = 3             # 記事名を書く役に読ませる資料の数(src/gen_sft_train.py の TITLE_READ_K と同じ)
N1_VALID_FRAC = 0.15      # 確認用に分ける割合。学習に使わない問いで検索の効果を測るため、回答の学習(0.05)より多めに取る(src/nav_lab_cells.py が使う)
N1_TITLE_MIN_CHARS = 2    # src/retrieve_run033.py の SELECT_TITLE_MIN_CHARS と同じ


def n1_norm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def n1_key(title):
    # 題名の照合用。末尾の括弧(曖昧さ回避)は除く(src/retrieve_run033.py の _sel_title_key と同じ)
    return re.sub(r"\([^()]*\)$", "", n1_norm(title))


for n1_name in ("rows.json", "retrieved.jsonl"):
    assert os.path.isfile(os.path.join(N1_RAW, n1_name)), "%s/%s がない。src/gen_sft_data20.py を先に最後まで実行する" % (N1_RAW, n1_name)
with open(os.path.join(N1_RAW, "rows.json"), encoding="utf-8") as f:
    n1_rows = json.load(f)
n1_ret = {}
with open(os.path.join(N1_RAW, "retrieved.jsonl"), encoding="utf-8") as f:
    for line in f:
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "contexts" in m and "base_top" in m:
            n1_ret[m["id"]] = m
n1_missing = sum(r["id"] not in n1_ret for r in n1_rows)
assert n1_missing == 0, "検索結果のない問いが %d 問ある。src/gen_sft_data20.py が最後まで終わっていない。ここで止める" % n1_missing
print("[nav-data1] 問い %d(JEMHopQA %d、JSQuAD %d、つないだ問い %d)"
      % (len(n1_rows), sum(r["source"] == "jemhopqa" for r in n1_rows), sum(r["source"] == "jsquad" for r in n1_rows),
         sum(r["source"] == "concat" for r in n1_rows)))


def n1_target(row):
    # 次に調べる記事の名前。決められなければ None
    nq = n1_norm(row["question"])
    if row["source"] == "concat":
        cands = [row["gold_titles"][1]]
    elif row["source"] == "jemhopqa":
        cands = [subject for subject, _ in row.get("evidence") or []]
    else:
        return None
    for t in cands:
        key = n1_key(t)
        if len(key) >= N1_TITLE_MIN_CHARS and key not in nq:
            return t
    return None


def n1_seen(key, chunks):
    return any(key in n1_norm(c["title"] + "\n" + c["text"]) for c in chunks)


n1_splits = {"train": [], "valid": []}
for n1_source in ("jemhopqa", "concat"):
    rows = [r for r in n1_rows if r["source"] == n1_source]
    kept = []
    n_no_target = n_top1 = n_top3 = n_top5 = 0
    n_route_a = n_in_ctx = n_new = n_mention = n_cand_title = 0
    for r in rows:
        target = n1_target(r)
        if target is None:
            n_no_target += 1
            continue
        key, m = n1_key(target), n1_ret[r["id"]]
        top = m["base_top"]
        s1, s3, s5 = n1_seen(key, top[:1]), n1_seen(key, top[:N1_READ_K]), n1_seen(key, top)
        n_top1 += s1
        n_top3 += s3
        n_top5 += s5
        if not s3:
            continue
        in_ctx = any(n1_key(c["title"]) == key for c in m["contexts"])       # run033 の資料 5 件に、その記事がすでに入っているか
        route_a = len(m.get("qtitles") or []) >= 2                            # 質問文に題名が 2 つ以上(A の道)
        n_route_a += route_a
        n_in_ctx += in_ctx
        n_new += (not in_ctx) and (not route_a)
        n_mention += any(n1_key(t) == key for t in m.get("mention_titles") or [])
        n_cand_title += any(n1_key(c["title"]) == key for c in top)
        kept.append({"id": r["id"], "source": n1_source, "type": r.get("type"), "question": r["question"],
                     "contexts": top, "answer": target, "answers": [target], "chunk_id": None,
                     "in_contexts_r33": in_ctx, "route_a": route_a})
    random.Random(N1_SEED).shuffle(kept)
    n_valid = max(1, int(len(kept) * N1_VALID_FRAC))
    n1_splits["valid"] += kept[:n_valid]
    n1_splits["train"] += kept[n_valid:]
    lens = sorted(len(k["answer"]) for k in kept) or [0]
    print("[nav-data1] %s: 問い %d、次に調べる記事を決められない %d(質問文に記事名が出てくる、など)"
          % (n1_source, len(rows), n_no_target))
    print("[nav-data1]   その記事の名前が出てくる: 1 位の資料 %d / 上位 3 件 %d / 上位 5 件 %d" % (n_top1, n_top3, n_top5))
    print("[nav-data1]   使う %d(上位 3 件に出てくる問い)、valid %d、記事名の長さ 中央値 %d / 最大 %d 文字"
          % (len(kept), n_valid, lens[len(lens) // 2], lens[-1]))
    print("[nav-data1]   使う問いのうち: run033 の資料 5 件にその記事がある %d / ない %d。A の道 %d。"
          "記事がなく A の道でもない(書く役で新しく取れる上限)%d。1 位の資料から題名で選ばれている %d。その記事が上位 5 件の資料の記事 %d"
          % (n_in_ctx, len(kept) - n_in_ctx, n_route_a, n_new, n_mention, n_cand_title))
    if n1_source == "jemhopqa":
        for typ in sorted({str(k["type"]) for k in kept}):
            print("[nav-data1]   %s: 使う %d" % (typ, sum(str(k["type"]) == typ for k in kept)))

random.Random(N1_SEED).shuffle(n1_splits["valid"])   # 学習の確認(先頭 100 件)に出どころが混ざるように
assert len({r["id"] for r in n1_splits["train"] + n1_splits["valid"]}) == len(n1_splits["train"]) + len(n1_splits["valid"]), "id が重複している"
assert len(n1_splits["train"]) >= 500, "学習に使う問いが少なすぎる(%d)。保存せずに止める" % len(n1_splits["train"])
os.makedirs(N1_OUT, exist_ok=True)
for n1_name, n1_out_rows in n1_splits.items():
    with open(os.path.join(N1_OUT, n1_name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in n1_out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
n1_counts = {name: {s: sum(r["source"] == s for r in rows_out) for s in ("jemhopqa", "concat")} for name, rows_out in n1_splits.items()}
print("[nav-data1] 保存した: %s(train %d %s / valid %d %s)"
      % (N1_OUT, len(n1_splits["train"]), n1_counts["train"], len(n1_splits["valid"]), n1_counts["valid"]))
drive.flush_and_unmount()
print("[nav-data1] 完了。Drive への書き込みが終わった")

# ---- ここまで ----
