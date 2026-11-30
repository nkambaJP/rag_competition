# =====================================================================
# bge リランカーの追加学習(Google Colab の T4 で実行すること)
# ---------------------------------------------------------------------
# 使い方:
#  1. 先に学習データを作っておく(ft001 は src/reranker_ft_data.py、ft002 は src/reranker_ft002_filter.py、ft003 は src/reranker_ft003_data.py、
#     ft005 は src/reranker_ft005_data.py)。
#  2. 新しい notebook を T4 ランタイムで開く(rag_baseline.ipynb とは別。[step0.1] のインストールは不要)。
#  3. 最初のセルで Drive をマウントする。
#       from google.colab import drive; drive.mount("/content/drive")
#  4. 次のセルに下の「ここから」〜「ここまで」を貼り付けて実行する。
#  5. 終わったら [ft-train] の行(損失と評価値だけ)を Claude Code に伝える。
#     FT_DIR/<FT_RUN>/train_log.json を experiments/configs/<FT_RUN>/ にコピーする。
#     train.jsonl / valid.jsonl はチャンクの本文を含むのでコピーしない。
#  6. 実験条件を変えるときは DATA_DIR と FT_RUN を変える(同じ名前だと上書きする)。
#
# 学習の中身:
#  - 1 ステップ = 質問 1 件の「正例 1 件 + 負例 N_NEG_PER_STEP 件」。正例が 1 位になるように
#    スコアを softmax して交差エントロピーを最小にする。BATCH_QUERIES 問ごとに重みを更新する。
#  - 入力の作り方とスコアは notebook の Reranker と同じ
#    (tokenizer(質問, 「タイトル\n本文」)、logits[:, 0] をそのままスコアにする)。
#  - valid.jsonl の MRR / Hit@1 を学習前と各エポックの後に測り、学習前より良いときだけ保存する。
#    この値は学習の進み具合を見るためのもの。採用の判断はプロキシ [P2] と LB で行う。
#
# 時間:
#  MAX_MINUTES を超えたら学習を打ち切り、そこまでの重みを評価して保存する。
#  T4 の接続中は単位が減るので、終わったらすぐランタイムを削除する。
#  メモリ不足で止まったら N_NEG_PER_STEP を 3 に減らす。
#
# 規約との関係:
#  - ベースは使用可能モデルの BAAI/bge-reranker-v2-m3。外部 API も他の LLM も使わない。
#  - 学習済みモデルは Hugging Face にアップロードする(公開・非公開どちらも可、締切 11/30 17:00)。
#    README にベースモデルと使用データ(JEMHopQA / JSQuAD、CC BY-SA 4.0。ft005 は JEMHopQA と auto-wiki-qa、配布チャンク)の帰属表示を書く。
# =====================================================================

# ---- ここから ----

import json, os, random, time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

DRIVE_ROOT = "/content/drive/MyDrive"
FT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_ft"
DATA_DIR = FT_DIR + "/data_ft005"   # train.jsonl / valid.jsonl のあるフォルダ(ft001 は FT_DIR、ft003 は data_ft003、ft004 は data_ft004)
FT_RUN = "ft005"          # 保存先のフォルダ名。条件を変えたら変える

BASE_MODEL = "BAAI/bge-reranker-v2-m3"
BASE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"   # notebook と同じ revision

MAX_LENGTH = 512          # 学習時の入力長(推論は 1024 のまま)。チャンクの大半は収まり、時間を節約できる
N_NEG_PER_STEP = 7        # 1 ステップで使う負例の数
BATCH_QUERIES = 4         # 何問ごとに重みを更新するか
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
EPOCHS = 2                # ft005 は 2(例が 2,000 件前後と少ないため)。ft004 までは 1
EVAL_BATCH_SIZE = 8
MAX_MINUTES = 120         # これを超えたら学習を打ち切って保存する(ft005 は 2,000 件前後 × 2 エポックで 40〜50 分の見込み。ft004 は 240、ft003 までは 150)
FT_SEED = 42

# GPU の確認(2026/11/19 追加。CPU のランタイムのまま始めると、終わらない)
assert torch.cuda.is_available(), "GPU がない(CPU のランタイム)。「ランタイム」→「ランタイムのタイプを変更」で T4 GPU を選んでから実行する"
assert os.path.isfile(os.path.join(DATA_DIR, "train.jsonl")), "学習データがない: %s(Drive のマウントと DATA_DIR を確かめる)" % DATA_DIR
device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"
random.seed(FT_SEED)
torch.manual_seed(FT_SEED)
if use_amp:
    torch.cuda.manual_seed_all(FT_SEED)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def to_examples(rows):
    # 正例ごとに 1 件。同じ質問に正例が 2 件あれば 2 件になる
    return [(r["query"], pos, r["neg"]) for r in rows for pos in r["pos"]]


train_examples = to_examples(read_jsonl(os.path.join(DATA_DIR, "train.jsonl")))
valid_examples = to_examples(read_jsonl(os.path.join(DATA_DIR, "valid.jsonl")))

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, revision=BASE_REVISION).to(device)


def score_batch(query, docs):
    tok = tokenizer([query] * len(docs), docs, padding=True, truncation=True,
                    max_length=MAX_LENGTH, return_tensors="pt").to(device)
    with torch.amp.autocast(device, dtype=torch.float16, enabled=use_amp):
        return model(**tok).logits[:, 0]


@torch.inference_mode()
def evaluate(examples):
    # 正例を負例と一緒に並べたときの順位から MRR と Hit@1 を出す
    model.eval()
    rr = hit = 0.0
    for query, pos, negs in examples:
        docs = [pos] + negs
        scores = []
        for i in range(0, len(docs), EVAL_BATCH_SIZE):
            scores.extend(score_batch(query, docs[i:i + EVAL_BATCH_SIZE]).float().cpu().tolist())
        rank = 1 + sum(s > scores[0] for s in scores[1:])
        rr += 1.0 / rank
        hit += rank == 1
    n = max(len(examples), 1)
    return {"mrr": rr / n, "hit1": hit / n}


save_dir = os.path.join(FT_DIR, FT_RUN)
total_steps = len(train_examples) * EPOCHS // BATCH_QUERIES
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * WARMUP_RATIO), total_steps)
scaler = torch.amp.GradScaler(device, enabled=use_amp)

history = [{"epoch": 0, "loss": None, "minutes": 0.0, **evaluate(valid_examples)}]
best_mrr = history[0]["mrr"]
saved_epoch = None
print("[ft-train] 学習前: 例 %d / valid %d、MRR %.4f、Hit@1 %.4f"
      % (len(train_examples), len(valid_examples), history[0]["mrr"], history[0]["hit1"]))

start = time.time()
stopped = False
for epoch in range(1, EPOCHS + 1):
    model.train()
    random.shuffle(train_examples)
    optimizer.zero_grad()
    running, n_running = 0.0, 0
    for i, (query, pos, negs) in enumerate(train_examples, 1):
        docs = [pos] + random.sample(negs, min(N_NEG_PER_STEP, len(negs)))
        logits = score_batch(query, docs)
        loss = torch.nn.functional.cross_entropy(logits.float().unsqueeze(0), torch.tensor([0], device=device))
        scaler.scale(loss / BATCH_QUERIES).backward()
        running += loss.item()
        n_running += 1
        if i % BATCH_QUERIES == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
        if i % 200 == 0:
            print("[ft-train] epoch %d: %d / %d、損失 %.4f、%.0f 分"
                  % (epoch, i, len(train_examples), running / n_running, (time.time() - start) / 60))
            running, n_running = 0.0, 0
        if (time.time() - start) / 60 > MAX_MINUTES:
            stopped = True
            print("[ft-train] MAX_MINUTES を超えたので打ち切る")
            break

    metrics = evaluate(valid_examples)
    minutes = (time.time() - start) / 60
    history.append({"epoch": epoch, "loss": running / max(n_running, 1), "minutes": minutes, **metrics})
    print("[ft-train] epoch %d 後: MRR %.4f、Hit@1 %.4f、%.0f 分" % (epoch, metrics["mrr"], metrics["hit1"], minutes))
    if metrics["mrr"] > best_mrr:
        best_mrr = metrics["mrr"]
        saved_epoch = epoch
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        print("[ft-train] 保存した: %s" % save_dir)
    if stopped:
        break

os.makedirs(save_dir, exist_ok=True)
params = {"data_dir": DATA_DIR, "base_model": BASE_MODEL, "base_revision": BASE_REVISION, "max_length": MAX_LENGTH,
          "n_neg_per_step": N_NEG_PER_STEP, "batch_queries": BATCH_QUERIES, "learning_rate": LEARNING_RATE,
          "weight_decay": WEIGHT_DECAY, "warmup_ratio": WARMUP_RATIO, "epochs": EPOCHS, "seed": FT_SEED,
          "n_train_examples": len(train_examples), "n_valid_examples": len(valid_examples)}
with open(os.path.join(save_dir, "train_log.json"), "w", encoding="utf-8") as f:
    json.dump({"params": params, "history": history, "saved_epoch": saved_epoch}, f, ensure_ascii=False, indent=2)
if saved_epoch is None:
    print("[ft-train] 学習前の MRR を超えなかったのでモデルは保存していない")
else:
    print("[ft-train] 完了: epoch %d を保存、MRR %.4f → %.4f" % (saved_epoch, history[0]["mrr"], best_mrr))

# Drive への書き込みを最後まで済ませる(2026/11/19 追加。重みは約 2.2 GB。済む前にランタイムを消すとファイルが欠ける)
from google.colab import drive
drive.flush_and_unmount()
print("[ft-train] Drive への書き込みまで済んだ。ランタイムを削除してよい")

# ---- ここまで ----
