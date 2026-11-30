# =====================================================================
# gen005 の学習データの作成(Google Colab の T4 で実行すること)
# ---------------------------------------------------------------------
# 目的:
#  gen001 と同じ質問(JEMHopQA train 全件 + JSQuAD train 1,000 件)に、run021 と同じ検索
#  (src/retrieve_run021.py、資料 5 件)で資料を付け、学習データを作る。
#  gen001 との違いは「資料の付け方」だけ(run009a の上位 3 件 → run021 の選び方の 5 件)。
#  run021 は、資料 3 件で学習した gen001 に資料 5 件を渡している。学習時と本番で資料の数と選び方をそろえる。
#  学習は src/gen_sft_train.py で行う(DATA_DIR と FT_RUN だけを変える)。
#
# 使い方(これまでのデータ作成の notebook のコピーから作る。提出には使わない):
#  1. [step1.1 config] を次のように変える。
#       RUN_ID = "gen_data5"
#       CONTEXT_TOP_K = 5
#     WORK_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_gen" はそのまま。他は run009a / run021 の設定のまま。
#  2. [step1.3 storage] の直後にある「セル A」の中身を、下の「セル A」に置き換える。
#     セル A がないと、[step2.1 data] が本番の質問を gen のフォルダに取得してしまう。
#  3. [step5.1 pipeline] の retrieve() の部分を、src/retrieve_run021.py の「ここから」〜「ここまで」に置き換える。
#  4. [step5.1 pipeline] の直後にある「セル B」の中身を、下の「セル B」に置き換える。
#  5. [step0.1 setup-install] → セッション再起動 → [step1.1 config] を選んで「以降のセルを実行」。
#     セル B の最後でわざとエラーを出して止める(正常)。[step6.1 retrieval] 以降は実行しない。
#  6. [gen-data5] の行(件数だけ)を Claude Code に伝える。
#     出力ファイルにはチャンクの本文と正解が入るので、Claude Code に見せない・リポジトリにコピーしない。
#  7. すぐランタイムを削除する。
#  途中で切れたら同じ手順でやり直す。検索済みの質問はセル B が飛ばす(retrieved.jsonl から続ける)。
#
# 作るデータ(規則は gen001 と同じ):
#  - 質問: JEMHopQA train 全件 + JSQuAD train から無作為に N_JSQUAD = 1,000 件(seed は gen001 と同じ)
#  - 資料: run021 の retrieve() の 5 件(本番で LLM に渡すものと同じ形・同じ並び)
#  - 正解の chunk_id: 5 件のうち、解答の文字列を含む最初のチャンク。
#    JEMHopQA の YES / NO の質問は、根拠の記事(derivations の主語)のタイトルを持つ最初のチャンク
#  - 5 件のどれも条件を満たさない質問は使わない
#  - 各例に、JEMHopQA の根拠のチャンク(記事名が主語と同じで、値を含むチャンク)が 5 件にすべてあるかの印
#    "evidence_all" を付ける(学習では使わない。あとで「根拠がそろっている例だけ」のデータを作るときに使う)
#  - 学習用と確認用(VALID_FRAC)に分ける
#
# 入力と出力:
#  出力  FT_DIR/data_gen005/retrieved.jsonl(途中経過、再開用)、train.jsonl、valid.jsonl
#
# 規約との関係:
#  - 使うデータは「使用可能データセット一覧」の JEMHopQA train と JSQuAD train。dev は評価専用で使わない。
#  - 本番の質問は使わない。セル A が WORK_DIR を確認して止める。
#  - 機械的な処理だけで、人手の選別も LLM も使わない。検索は配布のモデルと run021 のコードだけ。
#  - すべて Colab 上で行う。
#
# 時間(見込み): 質問 2,059 件の検索。gen001 のデータ作成は同じ件数で 90 分だった(検索の重さは同じ)。
# =====================================================================

# ---- セル A ここから([step1.3 storage] の直後) ----

import json, os, random, unicodedata, urllib.request

assert WORK_DIR.endswith("/LLM講座最終コンペ_gen"), "WORK_DIR が想定と違う。ここで止める"
assert RUN_ID == "gen_data5", "RUN_ID を gen_data5 にする"
FT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_ft"
DATA_TAG = ""             # 出力フォルダ名の末尾(2026/11/20 追加)。別の retrieve() で作り直すときに変える(run025 の検索なら "_r25")。"" なら元と同じ
OUT_DIR = FT_DIR + "/data_gen005" + DATA_TAG
N_JSQUAD = 1000           # JSQuAD train から使う質問の数(JEMHopQA train は全件)。gen001 と同じ
GEN_SEED = 42
JEMHOP_TRAIN_URL = "https://raw.githubusercontent.com/aiishii/JEMHopQA/main/corpus_ver1.2/train_ver1.2.json"
JSQUAD_TRAIN_URL = "https://raw.githubusercontent.com/yahoojapan/JGLUE/main/datasets/jsquad-v1.3/train-v1.3.json"


def fetch_json(url):
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read().decode("utf-8"))


def load_rows():
    rows = []
    for rec in fetch_json(JEMHOP_TRAIN_URL):
        evidence = []
        for subject, _, values in rec["derivations"]:
            values = values if isinstance(values, (list, tuple)) else [values]
            evidence.append([str(subject), [str(v) for v in values]])
        rows.append({"id": "j" + str(rec["qid"]), "source": "jemhopqa", "question": rec["question"],
                     "answer": str(rec["answer"]), "answers": [str(rec["answer"])],
                     "gold_titles": sorted({subject for subject, _, _ in rec["derivations"]}),
                     "type": str(rec.get("type")), "evidence": evidence})
    jsq = fetch_json(JSQUAD_TRAIN_URL)
    pool = []
    for art in (jsq["data"] if isinstance(jsq, dict) else jsq):
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                answers = [a["text"] for a in qa["answers"]]
                pool.append({"id": "s" + str(qa["id"]), "source": "jsquad", "question": qa["question"],
                             "answer": answers[0], "answers": sorted(set(answers)), "gold_titles": [art["title"]]})
    rows += random.Random(GEN_SEED).sample(pool, N_JSQUAD)
    return rows


GEN_ROWS = load_rows()
assert len({r["id"] for r in GEN_ROWS}) == len(GEN_ROWS), "質問の id が重複している"
# 学習用の質問を、notebook が読む形にして保存する
write_json(QUESTIONS_PATH, [{"q_id": r["id"], "question": r["question"]} for r in GEN_ROWS])
print("[gen-data5] 質問を保存した: %d 問(JEMHopQA %d、JSQuAD %d)"
      % (len(GEN_ROWS), sum(r["source"] == "jemhopqa" for r in GEN_ROWS), sum(r["source"] == "jsquad" for r in GEN_ROWS)))

# ---- セル A ここまで ----


# ---- セル B ここから([step5.1 pipeline] の直後) ----

import re, time

assert RERANKER_NAME == "bge" and sorted(RETRIEVERS) == ["bge", "bm25", "ruri"] and CONTEXT_TOP_K == 5, \
    "設定が想定と違う(RERANKER_NAME は bge、検索器 3 種類、CONTEXT_TOP_K は 5)。ここで止める"
assert globals().get("SELECT_PER_TITLE") == 2 and "_select_contexts" in globals() and "_AGENT_FINAL" not in globals(), \
    "[step5.1] の retrieve() が src/retrieve_run021.py / src/retrieve_run025.py のものになっていない。ここで止める"
# DATA_TAG と retrieve() の組み合わせを確かめる(2026/11/21。"" = run021 の検索、"_r25" = run025 の検索)
if DATA_TAG == "_r25":
    assert globals().get("SELECT_MENTION_TITLES") == 3 and globals().get("SELECT_MENTION_MODE") == "lead", \
        "DATA_TAG が _r25 なのに、[step5.1] の retrieve() が src/retrieve_run025.py のものになっていない。ここで止める"
else:
    assert "SELECT_MENTION_TITLES" not in globals(), \
        "DATA_TAG が空なのに、[step5.1] の retrieve() が src/retrieve_run021.py のものになっていない。ここで止める"
VALID_FRAC = 0.05         # 確認用に分ける割合(出どころごと)


def norm(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[\s「」『』()（）\[\]【】\"'、。,.]", "", s)
    return s.lower()


def norm_title(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


YES_NO = {"yes", "no", "はい", "いいえ"}


def pick_chunk(row, contexts):
    # 正解の chunk_id。条件を満たすものがなければ None(その質問は使わない)。gen001 と同じ規則
    if row["source"] == "jemhopqa" and norm(row["answer"]) in YES_NO:
        titles = {norm(t) for t in row["gold_titles"]}
        return next((c["chunk_id"] for c in contexts if norm(c["title"]) in titles), None)
    golds = [norm(a) for a in row["answers"] if norm(a)]
    return next((c["chunk_id"] for c in contexts if any(g in norm(c["title"] + c["text"]) for g in golds)), None)


def evidence_all(row, contexts):
    # JEMHopQA の根拠のチャンク(記事名が主語と同じで、値を含むチャンク)が、資料にすべてあるか。mh-eval と同じ判定
    if row["source"] != "jemhopqa" or not row.get("evidence"):
        return None
    return all(any(norm_title(c["title"]) == norm_title(t) and any(norm_title(v) and norm_title(v) in norm_title(c["text"]) for v in vals)
                   for c in contexts) for t, vals in row["evidence"])


os.makedirs(OUT_DIR, exist_ok=True)
RETRIEVED_PATH = os.path.join(OUT_DIR, "retrieved.jsonl")
retrieved = {}
if os.path.isfile(RETRIEVED_PATH):
    with open(RETRIEVED_PATH, encoding="utf-8") as f:
        for line in f:
            try:
                m = json.loads(line)
            except json.JSONDecodeError:
                continue          # 切断で途中まで書かれた行は捨てて、その質問は検索し直す
            retrieved[m["id"]] = m
    print("[gen-data5] 検索済み %d 問から続ける" % len(retrieved))

start = time.time()
n_new = 0
with open(RETRIEVED_PATH, "a", encoding="utf-8") as out:
    for row in GEN_ROWS:
        if row["id"] in retrieved:
            continue
        m = {"id": row["id"], "contexts": retrieve(row["question"])}
        out.write(json.dumps(m, ensure_ascii=False) + "\n")
        out.flush()
        retrieved[row["id"]] = m
        _BASE.pop(row["question"], None)   # 検索の途中結果はためない(メモリの節約)
        n_new += 1
        if n_new % 100 == 0:
            print("[gen-data5] %d / %d、%.0f 分" % (len(retrieved), len(GEN_ROWS), (time.time() - start) / 60))

splits = {"train": [], "valid": []}
for source in ("jemhopqa", "jsquad"):
    rows = [r for r in GEN_ROWS if r["source"] == source]
    kept = []
    for r in rows:
        contexts = retrieved[r["id"]]["contexts"]
        assert len(contexts) <= CONTEXT_TOP_K, "資料の数が CONTEXT_TOP_K を超えている"
        cid = pick_chunk(r, contexts)
        if cid is not None:
            kept.append({"id": r["id"], "source": source, "question": r["question"], "answer": r["answer"],
                         "answers": r["answers"], "contexts": contexts, "chunk_id": cid,
                         "type": r.get("type"), "evidence_all": evidence_all(r, contexts)})
    random.Random(GEN_SEED).shuffle(kept)
    n_valid = max(1, int(len(kept) * VALID_FRAC))
    splits["valid"] += kept[:n_valid]
    splits["train"] += kept[n_valid:]
    n_yes_no = sum(norm(k["answer"]) in YES_NO for k in kept)
    first = sum(k["chunk_id"] == k["contexts"][0]["chunk_id"] for k in kept)
    n_ctx = sorted(len(k["contexts"]) for k in kept)
    print("[gen-data5] %s: 質問 %d、使う %d(うち YES/NO %d、正解の chunk が 1 位 %d)、使わない %d、valid %d、資料の数 最小 %d / 最大 %d"
          % (source, len(rows), len(kept), n_yes_no, first, len(rows) - len(kept), n_valid,
             n_ctx[0] if n_ctx else 0, n_ctx[-1] if n_ctx else 0))
    if source == "jemhopqa":
        for typ in sorted({str(k["type"]) for k in kept}):
            ks = [k for k in kept if str(k["type"]) == typ]
            n_all = sum(1 for r in rows if str(r.get("type")) == typ)
            print("[gen-data5]   %s: 質問 %d、使う %d、そのうち根拠のチャンクが資料にすべてある %d"
                  % (typ, n_all, len(ks), sum(1 for k in ks if k["evidence_all"])))

for name, rows in splits.items():
    with open(os.path.join(OUT_DIR, name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("[gen-data5] 保存した: %s(train %d / valid %d、%.0f 分)"
      % (OUT_DIR, len(splits["train"]), len(splits["valid"]), (time.time() - start) / 60))

raise RuntimeError("[gen-data5] 完了。以降のセルを実行しないように、ここで止めている(正常)")

# ---- セル B ここまで ----
