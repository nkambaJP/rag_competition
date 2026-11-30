# =====================================================================
# run033 用 retrieve()(rag_baseline.ipynb の [step5.1 pipeline] に貼り付ける。実行は Google Colab)
# ---------------------------------------------------------------------
# 使い方:
#  run032 の notebook の [step5.1 pipeline] で、src/retrieve_run025.py を貼った部分
#  (その「ここから」の行から「ここまで」の行まで)を、下の「ここから」〜「ここまで」に置き換える。
#  同じセルの SEARCHERS / rrf / FUSIONS / fuse はそのまま残す。[step1.1 config] は run032 のまま(CONTEXT_TOP_K = 5)。
#  MULTIHOP_* と SELECT_* の値は retrieval_config.json に保存されないので、experiments/log.md に手で書く。
#
# run030(src/retrieve_run025.py)からの変更点(B の道だけ。候補を集めてリランクするところと、A の道は同じ):
#  B. 質問文に題名が出てくる記事が 2 つ未満のとき、「1 位の資料の本文に題名が出てくる、別の記事」から入れるチャンク
#     run030: 記事を 3 つまで選び、それぞれの先頭のチャンクを 1 件ずつ(L-L-L)
#     run033: 記事を 2 つまで選び、1 つ目の記事は先頭のチャンクと順位の最上位のチャンクの 2 件、2 つ目の記事は先頭のチャンク 1 件(LB-L)
#     選べた記事が 1 つだけのときは、どちらも先頭のチャンクと順位の最上位の 2 件(同じ)。
#  入れる件数は同じ(最大 3 件)。3 つ目の記事の先頭のチャンクの代わりに、1 つ目の記事の順位の最上位のチャンクが入る。
#  SELECT_MENTION_TITLES = 3、SELECT_MENTION_LAYOUT = ["L", "L", "L"] にすると、run030 と同じ結果になる。
#
# 根拠(2026/11/21、hop2-lab。src/hop2_lab_cells.py の「t2.LB-L」。experiments/log.md):
#  auto-wiki-qa を規則でつないだ 2 段の問い 894 問で、資料 5 件に答えを含むチャンクがある問いが 411 → 452、
#  根拠が 2 つともそろう問いが 290 → 326。JEMHopQA train の合成 392 問では 37 → 37、143 → 142(変わらない)。
#  注意: 手元の問いでの数。本番で効くかは LB で確かめる
#
# 規約との関係: run030 と同じ(質問文と検索結果、配布チャンクだけを使う。LLM は呼ばない。戻り値の形式は配布版と同じ。
#  質問に由来する数は表示しない。最初に表示するのは、配布チャンクの記事の数だけ)
#
# 時間の見込み: run030 と同じ
# =====================================================================

# ---- ここから ----

import json, os, re, time, unicodedata

# 複数段検索の設定(run009a のまま)
MULTIHOP_SEEDS = 2        # 1 回目のリランク上位から、2 回目の検索の手がかりにする記事の数
MULTIHOP_HOP_K = 20       # 手がかり 1 件あたり、2 回目の BM25 から足す候補の数

# 上位 CONTEXT_TOP_K 件の選び方(SELECT_MENTION_TITLES と SELECT_MENTION_LAYOUT が run033 の値。他は run021 の値)
SELECT_QTITLE = True      # A: 題名が質問文に出てくる記事から先に入れる
SELECT_QTITLE_MIN = 2     # A を使うのは、そういう記事がこの数以上あるとき
SELECT_QTITLE_TITLES = 2  # A で使う記事の数の上限
SELECT_MENTION = True     # B: 1 位の資料の本文に題名が出てくる別の記事から入れる
SELECT_MENTION_SKIP = 2   # B: 順位の上位この件数の資料の記事は「別の記事」に数えない
SELECT_PER_TITLE = 2      # A で、1 つの記事から入れるチャンクの数
SELECT_MENTION_TITLES = 2    # B: 選ぶ記事の数の上限(run030 は 3)
# B: 選んだ記事ごとに取るチャンク(順位の高い記事から順に)。"L" = 記事の先頭のチャンク、"B" = 順位の最上位のチャンク。
# "LB" は先頭と最上位の 2 件。選べた記事が 1 つだけで 1 文字のときは、"B" を足して 2 件にする(run030 は ["L", "L", "L"])
SELECT_MENTION_LAYOUT = ["LB", "L"]
assert len(SELECT_MENTION_LAYOUT) >= SELECT_MENTION_TITLES and all(set(code) <= {"L", "B"} and code for code in SELECT_MENTION_LAYOUT),     "SELECT_MENTION_LAYOUT は、L と B だけの文字列を SELECT_MENTION_TITLES 個以上"
SELECT_TITLE_MIN_CHARS = 2   # 照合に使う題名の最小の文字数

_BASE = {}                # 質問文 → (run009a の順位で並べた候補, リランクスコア)。mh-eval の [M2] が使う
_LEAD_ID = {}             # 題名 → その記事の先頭のチャンクの chunk_id(最小のもの)


def _build_lead_index():
    # 配布チャンクを 1 回読み通し、記事ごとに最小の chunk_id を覚える(質問は使わない)
    t0 = time.time()
    for name in CHUNK_FILES:
        with open(os.path.join(CHUNKS_DIR, name), encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                c = json.loads(line)
                cid = int(c["chunk_id"])
                if c["title"] not in _LEAD_ID or cid < _LEAD_ID[c["title"]]:
                    _LEAD_ID[c["title"]] = cid
    # chunk_id で読み直したチャンクが同じ記事のものかを、先頭の 200 記事で確かめる
    for title in sorted(_LEAD_ID)[:200]:
        got = get_chunks([_LEAD_ID[title]])[0]
        assert got["title"] == title and int(got["chunk_id"]) == _LEAD_ID[title], "chunk_id と get_chunks() の対応が想定と違う"
    print("[retrieve] 配布チャンクの記事 %d 件の、先頭のチャンクの番号を集めた(%.0f s)" % (len(_LEAD_ID), time.time() - t0))


if not _LEAD_ID:
    _build_lead_index()


def _rerank_scores(query, contexts):
    if not contexts:
        return []
    return list(reranker.score(query, [c["title"] + "\n" + c["text"] for c in contexts]))


def _sel_norm(s):
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("　", "").lower()


def _sel_title_key(title):
    # 題名の照合用。末尾の括弧(曖昧さ回避)は除く
    return re.sub(r"\([^()]*\)$", "", _sel_norm(title))


def _sel_fill(selected, ordered, k):
    # selected を先頭に、足りない分を順位の上から埋める
    out, ids = [], set()
    for c in list(selected) + list(ordered):
        if len(out) >= k:
            break
        if c["chunk_id"] in ids:
            continue
        out.append(c)
        ids.add(c["chunk_id"])
    return out


def _sel_qtitles(query, ordered):
    # 候補の記事のうち、題名が質問文に出てくるもの(順位の高い順)。他の題名に含まれる短い題名は除く
    nq = _sel_norm(query)
    found, seen = [], set()
    for c in ordered:
        if c["title"] in seen:
            continue
        seen.add(c["title"])
        key = _sel_title_key(c["title"])
        if len(key) >= SELECT_TITLE_MIN_CHARS and key in nq:
            found.append((c["title"], key))
    return [t for t, key in found if not any(key != other and key in other for _, other in found)]


def _sel_mention_titles(query, ordered):
    # 1 位の資料の本文に題名が出てくる、別の記事(順位の高い順に SELECT_MENTION_TITLES 記事まで)。
    # 質問文に出てくる題名と、上位 SELECT_MENTION_SKIP 件の記事は除く
    nq = _sel_norm(query)
    src = _sel_norm(ordered[0]["text"])
    seen = {c["title"] for c in ordered[:SELECT_MENTION_SKIP]}
    out = []
    for c in ordered:
        if len(out) >= SELECT_MENTION_TITLES:
            break
        if c["title"] in seen:
            continue
        seen.add(c["title"])
        key = _sel_title_key(c["title"])
        if len(key) >= SELECT_TITLE_MIN_CHARS and key in src and key not in nq:
            out.append(c["title"])
    return out


def _sel_lead(title, pool):
    # 記事の先頭のチャンク(候補の中に同じチャンクがあれば、候補のほうを返す)
    lead_id = _LEAD_ID.get(title)
    if lead_id is None:
        return []
    for c in pool:
        if int(c["chunk_id"]) == lead_id:
            return [c]
    return get_chunks([lead_id])


def _sel_layout_chunks(ordered, title, code):
    # 記事 title から、code の文字の順に 1 件ずつ取る(L = 先頭のチャンク、B = 順位の最上位。取ったものは重ねて取らない)。
    # src/hop2_lab_cells.py の l1_title_chunks と同じ
    pool = [c for c in ordered if c["title"] == title]   # 順位の高い順
    out, ids = [], set()
    for ch in code:
        cand = (_sel_lead(title, pool) if ch == "L" else []) + pool
        for c in cand:
            if c["chunk_id"] not in ids:
                out.append(c)
                ids.add(c["chunk_id"])
                break
    return out


def _select_contexts(query, ordered, k):
    # 順位で並んだ候補 ordered から k 件を選ぶ(並べ替えは呼び出し側で行う)
    if not ordered or k <= 1:
        return ordered[:k]
    qtitles = _sel_qtitles(query, ordered) if SELECT_QTITLE else []
    if len(qtitles) >= SELECT_QTITLE_MIN:
        first = []
        for title in qtitles[:SELECT_QTITLE_TITLES]:
            first += [c for c in ordered if c["title"] == title][:SELECT_PER_TITLE]
        return _sel_fill(first[:k - 1] if len(first) >= k else first, ordered, k)
    titles = _sel_mention_titles(query, ordered) if SELECT_MENTION else []
    if not titles:
        return ordered[:k]
    codes = list(SELECT_MENTION_LAYOUT[:len(titles)])
    if len(titles) == 1 and len(codes[0]) == 1:
        codes[0] = codes[0] + "B"
    picks = []
    for title, code in zip(titles, codes):
        picks += _sel_layout_chunks(ordered, title, code)
    picks = picks[:k - 1]
    keep = [c for c in ordered if c["title"] not in titles][:k - len(picks)]
    return _sel_fill(keep + picks, ordered, k)


def _base_rank(query):
    # run009a(src/retrieve_multihop.py、MULTIHOP_RESERVED = 0)と同じ処理。候補を元の質問のリランクスコアで並べる
    if query in _BASE:
        return _BASE[query]
    fused = fuse({name: SEARCHERS[name](query) for name in RETRIEVERS})
    first = get_chunks(fused[:RERANK_CANDIDATES])
    if not first:
        _BASE[query] = ([], {})
        return _BASE[query]
    score = {c["chunk_id"]: s for c, s in zip(first, _rerank_scores(query, first))}
    pool = {c["chunk_id"]: c for c in first}
    ranked = sorted(first, key=lambda c: (-score[c["chunk_id"]], c["chunk_id"]))
    seeds, seed_titles = [], set()
    for c in ranked:
        if len(seeds) >= MULTIHOP_SEEDS:
            break
        if c["title"] not in seed_titles:
            seeds.append(c)
            seed_titles.add(c["title"])
    hop = []
    for seed in seeds:
        hits = [cid for cid, _ in bm25.search(query + "\n" + seed["title"] + "\n" + seed["text"]) if cid not in pool]
        added = 0
        for c in get_chunks(hits):
            if added >= MULTIHOP_HOP_K:
                break
            if c["title"] in seed_titles or c["chunk_id"] in pool:
                continue
            pool[c["chunk_id"]] = c
            hop.append(c)
            added += 1
    score.update({c["chunk_id"]: s for c, s in zip(hop, _rerank_scores(query, hop))})
    ordered = sorted(pool.values(), key=lambda c: (-score[c["chunk_id"]], c["chunk_id"]))
    _BASE[query] = (ordered, score)
    return _BASE[query]


def retrieve(query):
    # 検索側の出口は、最終順位順のchunk_id・title・textを持つdictのリスト。
    if reranker is None or bm25 is None:
        # この検索はリランカーと BM25 が前提。どちらかがなければ配布版と同じ処理
        fused = fuse({name: SEARCHERS[name](query) for name in RETRIEVERS})
        candidate_ids = fused[:RERANK_CANDIDATES] if reranker is not None else fused[:CONTEXT_TOP_K]
        contexts = get_chunks(candidate_ids)
        if reranker is not None and contexts:
            scores = _rerank_scores(query, contexts)
            order = sorted(range(len(contexts)), key=lambda i: (-scores[i], contexts[i]["chunk_id"]))
            contexts = [contexts[i] for i in order[:CONTEXT_TOP_K]]
        return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in contexts]
    ordered, score = _base_rank(query)
    selected = _select_contexts(query, ordered, CONTEXT_TOP_K)
    extra = [c for c in selected if c["chunk_id"] not in score]   # 候補になかった、記事の先頭のチャンク
    if extra:
        score = dict(score)   # _BASE の中身は変えない
        score.update({c["chunk_id"]: s for c, s in zip(extra, _rerank_scores(query, extra))})
    contexts = sorted(selected, key=lambda c: (-score[c["chunk_id"]], c["chunk_id"]))
    return [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]} for c in contexts]

# ---- ここまで ----
