# =====================================================================
# 生成モデル Qwen3.5-0.8B の LoRA 学習(Google Colab の T4 で実行すること)
# ---------------------------------------------------------------------
# 使い方:
#  1. 先に src/gen_sft_data.py で FT_DIR/data_gen001 を作っておく。
#  2. 新しい notebook を T4 ランタイムで開く(rag_baseline.ipynb とは別。[step0.1] のインストールは不要)。
#  3. 最初のセルで Drive をマウントし、peft を入れ、torchao を外す。
#       from google.colab import drive; drive.mount("/content/drive")
#       !pip install -q peft
#       !pip uninstall -y torchao
#     (Colab に最初から入っている torchao 0.10.0 は新しい peft と合わず、get_peft_model が ImportError になる。
#      torchao はこの学習では使わない。外したら「セッションを再起動」してから、もう一度このセルから実行する)
#  4. 次のセルに下の「ここから」〜「ここまで」を貼り付けて実行する。
#     **まず SMOKE_TEST = True のまま実行する**(学習 16 件・確認 8 件で、読み込み → 学習 → 統合 → 保存までを数分で通す)。
#     [gen-train] の行を Claude Code に伝え、問題がなければ SMOKE_TEST = False にして同じセルを実行し直す。
#     途中でセッションが落ちた、または「メモリの空きが…しかない」と出て止まったときは、
#     「セッションを再起動」し、最初のセルとこのセルを実行し直す(途中経過から再開する)。
#     途中経過は Drive(FT_DIR/gen_ckpt_<FT_RUN>.pt)にも写すので、ランタイムが切れても、新しいランタイムで
#     同じ手順を踏めば続きから再開する。学習と確認が済んでいれば、保存だけを行う。
#     学習中はメモリが 100 件あたり約 1 GB 増える(原因は未特定)ので、本番では 2 回ほど自分で止まる。
#  5. 終わったら [gen-train] の行(損失と評価値だけ)を Claude Code に伝える。
#     FT_DIR/<FT_RUN>/train_log.json を experiments/configs/<FT_RUN>/ にコピーする。
#     data_gen001 の jsonl はチャンクの本文と正解を含むのでコピーしない。
#  6. すぐランタイムを削除する。
#
# 学習の中身:
#  - 入力: run003 の answer_prompt()(下にそのまま写してある)に質問と資料 3 件を入れ、
#    vLLM と同じく chat template(enable_thinking=False)で包んだもの
#  - 出力: {"answer":"…","chunk_id":整数} と終わりのトークン。損失は出力の部分だけで計算する
#  - LoRA を言語モデルの各層の線形層に付ける(付けた層の名前を表示する)。学習率 LEARNING_RATE、GRAD_ACCUM 件ごとに更新
#  - 学習前と学習後に、valid の損失と、valid の先頭 N_EVAL_GEN 件を貪欲に生成した EM / chunk_id の一致率を出す。
#    この値は学習の進み具合を見るためのもの(本番の vLLM は JSON の形を強制するので、学習前の値は低めに出る)。
#    採用の判断はプロキシ [P3] と LB で行う
#  - WITH_EVIDENCE = True(gen007 から): 入力は run024 の answer_prompt()、出力は
#    {"evidence":"…","answer":"…","chunk_id":整数}(答えの前に根拠を書き出す)。DATA_DIR の各行に evidence が要る
#    (src/gen_sft_data7.py)。確認の生成は、配布 notebook の parse_answer() と同じ読み方で採点する
#    (JSON として読めない出力は不正解になる)。本番では use_structured_outputs = False、max_new_tokens = 256 にする
#
# 保存のしかた(モデルの構造を元と同じにするため):
#  元のモデルのファイル(Hugging Face の指定 revision)をそのまま写し、LoRA を付けた重みだけを
#  「元の重み + LoRA の差分」に置き換えて保存する。config、トークナイザ、chat template、
#  重みの名前・形・型は元と同じになる(規約 6.1「最終提出物の生成に用いるモデルの構造は元モデルと同一」)。
#  保存先は FT_DIR/<FT_RUN>。プロキシ評価では [step7.1] の GENERATOR の "model" にこのパス、"revision" に None を書く。
#
# 時間(未測定): 例 約 1,800 件 × 1 エポック。T4 で 1 時間前後を見込む。MAX_MINUTES を超えたら打ち切って保存する。
#
# 規約との関係:
#  - ベースは使用可能モデルの Qwen/Qwen3.5-0.8B(notebook と同じ revision)。外部 API も他の LLM も使わない。
#  - 学習データは JEMHopQA train / JSQuAD train と配布チャンク。学習は Colab 上で行う。
#  - 学習済みモデルを提出に使うときは Hugging Face にアップロードし、GENERATOR の model / revision を書き換える
#    (公開 Q&A 11/02・11/03 で可と回答済み)。README にベースモデルと使用データの帰属表示を書く。
# =====================================================================

# ---- ここから ----

import ctypes, gc, json, math, os, random, re, shutil, sys, time, unicodedata

import psutil
import torch
from google.colab import drive
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

SMOKE_TEST = True         # まず True で全体を短く通す(保存先は <FT_RUN>_smoke)。問題がなければ False にして本番

DRIVE_ROOT = "/content/drive/MyDrive"
FT_DIR = DRIVE_ROOT + "/LLM講座最終コンペ_ft"
DATA_DIR = FT_DIR + "/data_gen001"
FT_RUN = "gen001"         # 保存先のフォルダ名。条件を変えたら変える

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
BASE_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"   # notebook の GENERATOR と同じ revision

MAX_SEQ_LEN = 4096        # これより長い例は使わない(件数を表示する)
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.0
WARMUP_RATIO = 0.05
EPOCHS = 1
GRAD_ACCUM = 8            # 何件ごとに重みを更新するか
N_EVAL_GEN = 100          # 生成して確かめる valid の件数
MAX_NEW_TOKENS = 64
MAX_MINUTES = 150         # これを超えたら学習を打ち切って保存する(エポック数を増やすときは、見込みの時間より長くする)
LEN_BUCKET = 128          # 学習時の系列の長さを、この数の倍数にそろえる(右側を詰め物で埋める)。0 にすると、そろえない(gen007 までと同じ)
FT_SEED = 42
WITH_EVIDENCE = False     # True: 答えの前に根拠を書き出す形で学習する(gen007 から。DATA_DIR の各行に evidence が要る)
TASK = "answer"           # "answer": 回答を書く役(これまでどおり)。"title": 次に調べる記事名を書く役(nav001 から。データは src/nav_data1.py)
TITLE_READ_K = 3          # TASK = "title" のとき、読ませる資料の数(元の質問でのリランクの上位)。検索のコードの値と同じにする

if WITH_EVIDENCE:
    MAX_NEW_TOKENS = 256  # evidence の分だけ出力が長い(本番の GENERATOR の max_new_tokens も 256 にする)

assert TASK in ("answer", "title"), "TASK は answer か title"
if TASK == "title":
    assert not WITH_EVIDENCE, "TASK = title のときは WITH_EVIDENCE = False にする"
    MAX_NEW_TOKENS = 32   # 記事名だけを書く

if SMOKE_TEST:
    FT_RUN += "_smoke"
    N_EVAL_GEN = 4
    GRAD_ACCUM = 1        # 試運転でも重みが実際に更新されることを確かめるため、1 件ごとに更新する(16 回)

# このセルは最後に Drive を外す(flush_and_unmount)。試運転のあとに実行し直すときのために、毎回ここでつなぐ
drive.mount("/content/drive")

# Drive の空き容量の確認。保存する重みは約 1.7 GB。gen001 の 1 回目は Drive の使用率 92% で、重みのファイルが届かなかった
drive_free_gb = shutil.disk_usage(FT_DIR).free / 1e9
print("[gen-train] Drive の空き %.1f GB" % drive_free_gb)
print("[gen-train] WITH_EVIDENCE = %s、MAX_NEW_TOKENS = %d、EPOCHS = %d、LEN_BUCKET = %d" % (WITH_EVIDENCE, MAX_NEW_TOKENS, EPOCHS, LEN_BUCKET))
if TASK == "title":
    print("[gen-train] TASK = title(記事名を書く役)。読ませる資料 %d 件。確認の表示は、EM = 記事名の完全一致、chunk = 末尾の括弧を除いた一致、JSON = 空でない出力" % TITLE_READ_K)
assert drive_free_gb > 3, "Drive の空きが 3 GB 未満。不要なモデルを消してゴミ箱を空にしてから実行する"
import peft, transformers
print("[gen-train] 版: python %s、torch %s、transformers %s、peft %s"
      % (sys.version.split()[0], torch.__version__, transformers.__version__, peft.__version__))
# GPU の確認(2026/11/18 追加。gen008 の 1 回目は CPU のランタイムで始まり、学習前の確認から先へ進まないまま 3 時間たった)
assert torch.cuda.is_available(), "GPU がない(CPU のランタイム)。「ランタイム」→「ランタイムのタイプを変更」で T4 GPU を選んでから実行する"

# 途中経過の保存(2026/11/13 追加。gen007 の学習がメモリ不足でセッションごと落ちたため)
#  学習の途中経過を CKPT_EVERY 件ごとにランタイムのディスク(/content)に保存し、Drive にも写す。
#  同じセルを実行し直すと続きから再開する。ランタイムが切れても、Drive の写しから再開する
#  (2026/11/13 追加。学習と確認が済んだあと、保存の前にランタイムが切れて、/content の途中経過ごと失った)。
#  メモリの空きが MIN_FREE_RAM_GB を下回ったら、落ちる前に自分で止まる(再起動して実行し直せば続きから)。
#  メモリが増える原因は未特定。lru_cache を空にしても減らず、CPU 上の大きなテンソルも残っていなかった
CKPT_PATH = "/content/gen_ckpt_%s.pt" % FT_RUN
CKPT_DRIVE = FT_DIR + "/gen_ckpt_%s.pt" % FT_RUN     # Drive の写し(約 130 MB)。保存まで終わったら消す
CKPT_EVERY = 96 if not SMOKE_TEST else 8    # GRAD_ACCUM の倍数にする(重みの更新の直後に保存する)
MIN_FREE_RAM_GB = 2.5      # 学習の途中で、空きがこれを下回ったら止まる(96 件で約 1 GB 増えるので、次の保存までの分を見込む)
MIN_FREE_SAVE_GB = 2.5     # 保存の前に、空きがこれを下回っていたら止まる(保存では元の重み 1.75 GB を読み込む)
assert CKPT_EVERY % GRAD_ACCUM == 0, "CKPT_EVERY は GRAD_ACCUM の倍数にする"
CKPT_META = {"ft_run": FT_RUN, "data_dir": DATA_DIR, "with_evidence": WITH_EVIDENCE, "epochs": EPOCHS,
             "grad_accum": GRAD_ACCUM, "learning_rate": LEARNING_RATE, "lora_r": LORA_R, "seed": FT_SEED}
if TASK != "answer":
    CKPT_META.update({"task": TASK, "title_read_k": TITLE_READ_K})


def ram_gb():
    vm = psutil.virtual_memory()
    return (vm.total - vm.available) / 1e9, vm.available / 1e9


def trim_memory():
    # 使い終わったメモリを OS に返す。Python が解放しても、C のライブラリが抱えたままになる分がある
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def fmt(x):
    return "—" if x is None else "%.3f" % x


print("[gen-train] メモリ: 使用 %.1f GB / 空き %.1f GB(開始時)" % ram_gb())

device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"
random.seed(FT_SEED)
torch.manual_seed(FT_SEED)


# run003 の answer_prompt()(src/answer_prompt_run003.py と同じ。変えるときは両方を変える)
def answer_prompt(question, contexts):
    # contexts は検索順位の順(1 位が先頭)。逆順にして 1 位を最後、つまり質問の直前に置く
    ordered = list(reversed(contexts))
    context_text = "\n\n".join(
        "[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in ordered
    )
    return (
        "質問: " + question + "\n\n"
        "次の資料を読んで、この質問に答えてください。資料は、後ろにあるものほど質問との関連が高いです。\n\n"
        "資料:\n" + context_text + "\n\n"
        "答え方:\n"
        "- 答えが1つの資料だけでは分からないときは、複数の資料の情報を組み合わせて答えてください。\n"
        "- 資料から確実に分からないときも、最も可能性が高い答えを必ず1つ書いてください。\n"
        "- answer には答えそのもの(人名・地名・作品名・組織名・数値・日付など)だけを短く書いてください。文や説明は書かないでください。\n"
        "- chunk_id には、答えの根拠として最も直接的な資料の chunk_id を整数で1つ書いてください。\n"
        "- JSON だけを返してください。形式: {\"answer\":\"回答\",\"chunk_id\":整数}\n\n"
        "質問: " + question
    )


if WITH_EVIDENCE:
    # run024 の answer_prompt()(src/answer_prompt_run024.py と同じ。変えるときは両方を変える)
    def answer_prompt(question, contexts):
        ordered = list(reversed(contexts))
        context_text = "\n\n".join(
            "[chunk_id=%d] %s\n%s" % (c["chunk_id"], c["title"], c["text"]) for c in ordered
        )
        return (
            "質問: " + question + "\n\n"
            "次の資料を読んで、この質問に答えてください。資料は、後ろにあるものほど質問との関連が高いです。\n\n"
            "資料:\n" + context_text + "\n\n"
            "答え方:\n"
            "- 答えが1つの資料だけでは分からないときは、複数の資料の情報を組み合わせて答えてください。\n"
            "- 資料から確実に分からないときも、最も可能性が高い答えを必ず1つ書いてください。\n"
            "- evidence には、答えを決めるのに使う事実を、資料から短く書き出してください。\n"
            "- answer には答えそのもの(人名・地名・作品名・組織名・数値・日付など)だけを短く書いてください。文や説明は書かないでください。\n"
            "- chunk_id には、答えの根拠として最も直接的な資料の chunk_id を整数で1つ書いてください。\n"
            "- JSON だけを返してください。形式: {\"evidence\":\"資料から書き出した事実\",\"answer\":\"回答\",\"chunk_id\":整数}\n\n"
            "質問: " + question
        )


# 記事名を書く役のプロンプト(TASK = "title")。検索のコード(記事名を書かせる retrieve() の nav_prompt)と同じにする。変えるときは両方を変える
def title_prompt(question, contexts):
    # contexts は元の質問でのリランクの順(1 位が先頭)。逆順にして 1 位を最後、つまり質問の直前に置く
    ordered = list(reversed(contexts))
    context_text = "\n\n".join("%s\n%s" % (c["title"], c["text"]) for c in ordered)
    return (
        "質問: " + question + "\n\n"
        "次の資料は、この質問で検索して見つかったものです。資料は、後ろにあるものほど質問との関連が高いです。\n\n"
        "資料:\n" + context_text + "\n\n"
        "この質問に答えるために、次に調べる Wikipedia の記事の名前を1つだけ書いてください。"
        "記事の名前だけを書き、説明は書かないでください。\n\n"
        "質問: " + question
    )


def title_key(s):
    # 記事名のゆるい照合用(src/retrieve_run033.py の _sel_title_key と同じ。末尾の括弧は除く)
    s = unicodedata.normalize("NFKC", str(s if s is not None else "")).replace(" ", "").replace("　", "").lower()
    return re.sub(r"\([^()]*\)$", "", s)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def norm(s):
    s = unicodedata.normalize("NFKC", str(s if s is not None else ""))
    s = re.sub(r"[\s「」『』()（）\[\]【】\"'、。,.]", "", s)
    return s.lower()


tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
END_TEXT = "<|im_end|>"
assert len(tokenizer(END_TEXT, add_special_tokens=False)["input_ids"]) == 1, "終わりのトークンが 1 つにならない"
PAD_ID = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id   # 系列の長さをそろえるときの詰め物


def prompt_text(row):
    # vLLM の llm.chat と同じく、chat template を文字列にしてからトークンに分ける
    if TASK == "title":
        content = title_prompt(row["question"], row["contexts"][:TITLE_READ_K])
    else:
        content = answer_prompt(row["question"], row["contexts"])
    messages = [{"role": "user", "content": content}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def target_text(row):
    if TASK == "title":
        return row["answer"]          # 記事名だけ(JSON にしない)
    target = {"answer": row["answer"], "chunk_id": row["chunk_id"]}
    if WITH_EVIDENCE:
        # evidence を先に書かせる(答えの前の書き出し)。本番の parse_answer() は answer と chunk_id だけを取り出す
        assert row.get("evidence"), "evidence のない行がある(DATA_DIR が gen007 以降のデータではない)"
        target = {"evidence": row["evidence"], **target}
    return json.dumps(target, ensure_ascii=False, separators=(",", ":"))


def to_example(row):
    p = tokenizer(prompt_text(row), add_special_tokens=False)["input_ids"]
    t = tokenizer(target_text(row) + END_TEXT, add_special_tokens=False)["input_ids"]
    return {"row": row, "prompt_ids": p, "target_ids": t}


def load_examples(name, limit=None):
    rows = read_jsonl(os.path.join(DATA_DIR, name + ".jsonl"))[:limit]
    examples = [to_example(r) for r in rows]
    kept = [e for e in examples if len(e["prompt_ids"]) + len(e["target_ids"]) <= MAX_SEQ_LEN]
    return kept, len(examples) - len(kept)


train_examples, n_long_train = load_examples("train", 16 if SMOKE_TEST else None)
valid_examples, n_long_valid = load_examples("valid", 8 if SMOKE_TEST else None)
lengths = sorted(len(e["prompt_ids"]) + len(e["target_ids"]) for e in train_examples)
print("[gen-train] 例 train %d / valid %d(長すぎて外した train %d / valid %d)、トークン数 中央値 %d / 最大 %d"
      % (len(train_examples), len(valid_examples), n_long_train, n_long_valid, lengths[len(lengths) // 2], lengths[-1]))

model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.float16).to(device)
model.config.use_cache = False

# 言語モデルの各層の線形層に LoRA を付ける(画像側の層と出力層には付けない)
leaf_names = sorted({n.split(".")[-1] for n, m in model.named_modules()
                     if isinstance(m, torch.nn.Linear) and ".layers." in n
                     and not any(k in n for k in ("visual", "vision", "mtp"))})
print("[gen-train] LoRA を付ける層:", leaf_names)
lora_config = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                         target_modules=leaf_names, task_type="CAUSAL_LM")
model = get_peft_model(model, lora_config)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()   # LoRA の重みは float32 で持つ(GradScaler のため)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
trim_memory()
print("[gen-train] メモリ: 使用 %.1f GB / 空き %.1f GB(モデルの読み込みのあと)" % ram_gb())
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("[gen-train] 学習するパラメータ %.1f M / 全体 %.1f M"
      % (n_trainable / 1e6, sum(p.numel() for p in model.parameters()) / 1e6))


def example_loss(e):
    # 出力の部分(target)だけで損失を出す。logits は末尾の必要な分だけ計算してメモリを節約する
    # LEN_BUCKET > 0 のとき、系列の長さを LEN_BUCKET の倍数にそろえる(2026/11/14 追加)。
    #  学習中にシステム RAM が 1 件あたり約 11 MB 増え続ける原因が、「1 件ごとに系列の長さが違うこと」かどうかを確かめるため。
    #  右側を詰め物で埋めるだけなので、因果的なモデルでは、もとの位置の出力は変わらない(損失は詰め物の位置を使わない)。
    seq = e["prompt_ids"] + e["target_ids"]
    n_t = len(e["target_ids"])
    pad = (-len(seq)) % LEN_BUCKET if LEN_BUCKET else 0
    keep = n_t + 1 + pad                      # もとの末尾 n_t + 1 個と、詰め物の分
    if LEN_BUCKET:
        keep = min(len(seq) + pad, keep + (-keep) % 64)   # 取り出す個数も 64 の倍数にそろえる
    ids = torch.tensor([seq + [PAD_ID] * pad], device=device)
    with torch.amp.autocast(device, dtype=torch.float16, enabled=use_amp):
        logits = model(input_ids=ids, logits_to_keep=keep).logits
    first = keep - (n_t + 1 + pad)            # 取り出した中で、もとの末尾 n_t + 1 個が始まる位置
    logits = logits[0, first:first + n_t].float()
    return torch.nn.functional.cross_entropy(logits, torch.tensor(e["target_ids"], device=device))


def parse_output(text):
    try:
        payload = json.loads(text.strip())
        if isinstance(payload, dict):
            return payload.get("answer"), payload.get("chunk_id")
    except json.JSONDecodeError:
        pass
    m = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    c = re.search(r'"chunk_id"\s*:\s*(\d+)', text)
    return (m.group(1) if m else None), (int(c.group(1)) if c else None)


def parse_like_notebook(raw):
    # 配布 notebook の parse_answer()([step7.2]、編集不可)と同じ読み方。WITH_EVIDENCE のときの確認に使う
    # (出力全体が JSON として読めないと、先頭が {"answer" でない限り回答を取り出せない)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        answer, cid = payload.get("answer"), payload.get("chunk_id")
    else:
        m = re.match(r'\s*\{\s*"answer"\s*:\s*"((?:[^"\\]|\\.)*)', raw)
        answer, cid = (m.group(1) if m else None), None
    if not isinstance(answer, str):
        answer = None
    if isinstance(cid, str) and cid.strip().isdigit():
        cid = int(cid.strip())
    if not isinstance(cid, int) or isinstance(cid, bool) or cid < 0:
        cid = None
    return answer, cid


@torch.inference_mode()
def evaluate(gen=True):
    # gen=False のときは損失だけ(生成はしない)。学習前の生成は時間がかかるうえ、判断に使わないので本番では省く
    model.eval()
    total = 0.0
    for e in valid_examples:
        total += example_loss(e).item()
    if not gen:
        model.train()
        return {"valid_loss": total / max(len(valid_examples), 1), "em": None, "chunk": None, "json_ok": None}
    em = chunk = json_ok = 0
    for e in valid_examples[:N_EVAL_GEN]:
        ids = torch.tensor([e["prompt_ids"]], device=device)
        with torch.amp.autocast(device, dtype=torch.float16, enabled=use_amp):
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW_TOKENS,
                                 do_sample=False, use_cache=True, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        text = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        if TASK == "title":
            answer = (text.strip().split("\n") or [""])[0].strip()
            json_ok += answer != ""
            em += norm(answer) != "" and any(norm(answer) == norm(g) for g in e["row"]["answers"])
            chunk += title_key(answer) != "" and any(title_key(answer) == title_key(g) for g in e["row"]["answers"])
            continue
        answer, cid = parse_like_notebook(text) if WITH_EVIDENCE else parse_output(text)
        json_ok += answer is not None
        em += norm(answer) != "" and any(norm(answer) == norm(g) for g in e["row"]["answers"])
        chunk += cid == e["row"]["chunk_id"]
    n_gen = max(min(N_EVAL_GEN, len(valid_examples)), 1)
    model.train()
    return {"valid_loss": total / max(len(valid_examples), 1), "em": em / n_gen, "chunk": chunk / n_gen, "json_ok": json_ok / n_gen}


total_updates = math.ceil(len(train_examples) * EPOCHS / GRAD_ACCUM)
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = get_linear_schedule_with_warmup(optimizer, int(total_updates * WARMUP_RATIO), total_updates)
# 損失の倍率の初期値。既定の 65536 だと fp16 の勾配があふれて最初の数回の更新が飛ばされる(試運転では 2 回とも飛んだ)
scaler = torch.amp.GradScaler(device, init_scale=2.0 ** 10, enabled=use_amp)
n_updates, n_skipped = 0, 0
stopped = False


def save_ckpt(epoch, i, order, epoch_sum, minutes, epoch_done=False):
    # epoch_done=True は、その epoch の学習と確認(evaluate)まで済んだ状態。再開したときに学習も確認もやり直さない
    state = {"meta": dict(CKPT_META, n_train=len(train_examples)), "epoch": epoch, "i": i, "order": order,
             "epoch_sum": epoch_sum, "minutes": minutes, "n_updates": n_updates, "n_skipped": n_skipped, "history": history,
             "epoch_done": epoch_done, "stopped": stopped,
             "lora": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
             "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()}
    torch.save(state, CKPT_PATH + ".tmp")
    os.replace(CKPT_PATH + ".tmp", CKPT_PATH)
    del state
    try:
        shutil.copyfile(CKPT_PATH, CKPT_DRIVE + ".tmp")
        os.replace(CKPT_DRIVE + ".tmp", CKPT_DRIVE)
    except OSError as exc:
        print("[gen-train] 途中経過を Drive に写せなかった(学習は続ける。/content には保存してある):", type(exc).__name__)


def stop_if_low_memory(where, need=None):
    free = ram_gb()[1]
    if free < (MIN_FREE_RAM_GB if need is None else need):
        try:
            drive.flush_and_unmount()      # 途中経過の写しを Drive に届けてから止まる
        except Exception:
            pass
        raise RuntimeError("[gen-train] メモリの空きが %.1f GB しかない(%s)。途中経過は保存してある(Drive にも写してある)。"
                           "「ランタイム」→「セッションを再起動」をして、最初のセルとこのセルをもう一度実行する(続きから再開する)"
                           % (free, where))


resume = None
for ckpt_file in (CKPT_PATH, CKPT_DRIVE):      # 同じランタイムなら /content のほうが新しい。なければ Drive の写し
    if resume is not None or not os.path.isfile(ckpt_file):
        continue
    try:
        state = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    except Exception as exc:
        print("[gen-train] 途中経過のファイルを読めないので使わない: %s(%s)" % (ckpt_file, type(exc).__name__))
        continue
    if state["meta"] == dict(CKPT_META, n_train=len(train_examples)):
        resume = state
        print("[gen-train] 途中経過のファイル:", ckpt_file)
    else:
        print("[gen-train] 途中経過のファイルは設定が違うので使わない:", ckpt_file)
    del state

t0 = time.time()
if resume is None:
    history = [{"epoch": 0, "train_loss": None, "minutes": 0.0, **evaluate(gen=SMOKE_TEST)}]
    h = history[0]
    print("[gen-train] 学習前: 更新 %d 回、valid 損失 %.4f、EM %s、chunk %s、JSON %s(%.0f 分)"
          % (total_updates, h["valid_loss"], fmt(h["em"]), fmt(h["chunk"]), fmt(h["json_ok"]), (time.time() - t0) / 60))
    print("[gen-train] メモリ: 使用 %.1f GB / 空き %.1f GB(学習前の確認のあと)" % ram_gb())
    start_epoch, minutes_before = 1, 0.0
    trim_memory()
else:
    params_by_name = dict(model.named_parameters())
    with torch.no_grad():
        for n, t in resume["lora"].items():
            params_by_name[n].copy_(t.to(params_by_name[n].device, params_by_name[n].dtype))
    optimizer.load_state_dict(resume["optimizer"])
    scheduler.load_state_dict(resume["scheduler"])
    scaler.load_state_dict(resume["scaler"])
    history, n_updates, n_skipped = resume["history"], resume["n_updates"], resume["n_skipped"]
    start_epoch, minutes_before = resume["epoch"], resume["minutes"]
    stopped = bool(resume.get("stopped"))
    if resume.get("epoch_done"):
        # その epoch は学習も確認も済んでいる。最後の epoch(または時間切れで打ち切ったあと)なら、保存だけを行う
        start_epoch = EPOCHS + 1 if stopped else resume["epoch"] + 1
        print("[gen-train] 途中経過から再開する: epoch %d の学習と確認まで済み(更新 %d 回、学習 %.0f 分)。%s"
              % (resume["epoch"], n_updates, minutes_before,
                 "保存だけを行う" if start_epoch > EPOCHS else "次の epoch から続ける"))
    else:
        print("[gen-train] 途中経過から再開する: epoch %d の %d / %d 件まで済み(更新 %d 回、それまでの学習 %.0f 分)"
              % (resume["epoch"], resume["i"], len(train_examples), n_updates, minutes_before))

start = time.time()
model.train()
for _ in range(1, start_epoch):
    random.shuffle(list(range(len(train_examples))))   # 済んだ epoch の分だけ乱数を進める(あとの epoch の並びを、通しで走らせたときと同じにする)
for epoch in range(start_epoch, EPOCHS + 1):
    # 並び順は番号のリストで持つ(途中から再開できるように)。random.shuffle の結果は、これまでの版と同じ並びになる
    order = list(range(len(train_examples)))
    random.shuffle(order)
    done, epoch_sum = 0, 0.0
    if resume is not None and epoch == resume["epoch"]:
        order, done, epoch_sum = resume["order"], resume["i"], resume["epoch_sum"]
    optimizer.zero_grad()
    running, n_running, i = 0.0, 0, done
    for i, idx in enumerate(order, 1):
        if i <= done:
            continue
        loss = example_loss(train_examples[idx])
        scaler.scale(loss / GRAD_ACCUM).backward()
        running += loss.item()
        epoch_sum += loss.item()
        n_running += 1
        del loss
        if i % GRAD_ACCUM == 0 or i == len(order):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            n_updates += 1
            n_skipped += scaler.get_scale() < scale_before   # 倍率が下がった = 勾配があふれてこの更新は飛ばされた
            scheduler.step()
            optimizer.zero_grad()
            trim_memory()
        minutes = minutes_before + (time.time() - start) / 60
        if i % (8 if SMOKE_TEST else 100) == 0:
            print("[gen-train] epoch %d: %d / %d、損失 %.4f、%.0f 分、メモリ 使用 %.1f GB / 空き %.1f GB"
                  % ((epoch, i, len(order), running / max(n_running, 1), minutes) + ram_gb()))
            running, n_running = 0.0, 0
        if i % CKPT_EVERY == 0 or i == len(order):
            save_ckpt(epoch, i, order, epoch_sum, minutes)
            trim_memory()
            print("[gen-train] メモリ: 使用 %.1f GB / 空き %.1f GB(%d 件、途中経過の保存のあと)" % (ram_gb() + (i,)))
            stop_if_low_memory("%d / %d 件" % (i, len(order)))
        if (time.time() - start) / 60 > MAX_MINUTES:
            stopped = True
            print("[gen-train] MAX_MINUTES を超えたので打ち切る")
            break
    trim_memory()
    metrics = evaluate()
    trim_memory()
    history.append({"epoch": epoch, "train_loss": epoch_sum / max(i, 1), "minutes": minutes_before + (time.time() - start) / 60,
                    "n_updates": n_updates, "n_skipped": n_skipped, **metrics})
    save_ckpt(epoch, i, order, epoch_sum, history[-1]["minutes"], epoch_done=True)   # ここまで済めば、再開しても保存だけで済む
    print("[gen-train] epoch %d 後: valid 損失 %.4f、EM %.3f、chunk %.3f、JSON %.3f、%.0f 分(重みの更新 %d 回、うち飛ばされた %d 回)"
          % (epoch, metrics["valid_loss"], metrics["em"], metrics["chunk"], metrics["json_ok"], history[-1]["minutes"],
             n_updates, n_skipped))
    print("[gen-train] メモリ: 使用 %.1f GB / 空き %.1f GB(確認の生成のあと)" % ram_gb())
    if stopped:
        break

# 保存の前にメモリを空ける(保存では元のモデルの重み 1.75 GB を読み込む)
optimizer.zero_grad()
trim_memory()
print("[gen-train] メモリ: 使用 %.1f GB / 空き %.1f GB(保存の前)" % ram_gb())
stop_if_low_memory("保存の前", MIN_FREE_SAVE_GB)


# ---- 保存: 元のモデルのファイルを写し、LoRA を付けた重みだけを置き換える ----
def lora_factors():
    # LoRA の A・B(小さい行列)だけを取り出す。差分(元の重みと同じ大きさ)は、保存のときに重みごとに 1 つずつ作る
    # (2026/11/13 変更。まとめて作ると約 2.4 GB のメモリを使い、保存の段階でメモリが足りなくなるおそれがあった)
    factors = {}
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and "default" in getattr(module, "lora_A", {}):
            a = module.lora_A["default"].weight.detach().float().cpu()
            b = module.lora_B["default"].weight.detach().float().cpu()
            factors[name.replace("base_model.model.", "", 1) + ".weight"] = (a, b, float(module.scaling["default"]))
    return factors


def delta_of(train_key):
    a, b, scale = factors[train_key]
    return (b @ a) * scale


def match_key(key, original_keys):
    # 学習時の名前(例: model.layers.3.mlp.gate_proj.weight)を元のファイルの名前に対応させる
    if key in original_keys:
        return key
    tail = re.search(r"layers\.\d+\..*$", key).group(0)
    found = [k for k in original_keys if k.endswith("." + tail) and not any(s in k for s in ("visual", "vision", "mtp"))]
    if len(found) != 1:
        raise RuntimeError("重みの名前を対応させられない: %s → %s" % (key, found))
    return found[0]


save_dir = os.path.join(FT_DIR, FT_RUN)
src_dir = snapshot_download(BASE_MODEL, revision=BASE_REVISION)
shard_files = sorted(f for f in os.listdir(src_dir) if f.endswith(".safetensors"))
key_to_file = {}
for f in shard_files:
    with safe_open(os.path.join(src_dir, f), framework="pt") as so:
        for k in so.keys():
            key_to_file[k] = f

factors = lora_factors()
max_delta = max(delta_of(k).abs().max().item() for k in factors)
assert max_delta > 0, "LoRA の差分がすべて 0(重みが一度も更新されていない)。保存せずに止める"
mapping = {match_key(k, key_to_file): k for k in factors}
assert len(mapping) == len(factors), "1 つの元の重みに 2 つ以上の LoRA が対応している"

# 対応が正しいかの確認: 学習時のモデルの元の重みと、ファイルの重みがほぼ同じであること
check_orig, check_train = next(iter(mapping.items()))
base_weight = dict(model.named_modules())["base_model.model." + check_train[:-len(".weight")]].base_layer.weight
with safe_open(os.path.join(src_dir, key_to_file[check_orig]), framework="pt") as so:
    file_weight = so.get_tensor(check_orig)
diff = (base_weight.detach().float().cpu() - file_weight.float()).abs().max().item()
assert base_weight.shape == file_weight.shape and diff < 1e-2, "重みの対応が正しくない(%s、差 %.4f)" % (check_orig, diff)

# ここから先は学習時のモデルを使わない(LoRA の A・B は factors に取り出してある)。メモリを空けてから重みを読み込む
del base_weight, file_weight
model = None
optimizer = None
trim_memory()

os.makedirs(save_dir, exist_ok=True)
for f in os.listdir(src_dir):
    if f.endswith(".safetensors"):
        continue
    src, dst = os.path.join(src_dir, f), os.path.join(save_dir, f)
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy(src, dst)
n_written = 0
for f in shard_files:
    tensors = load_file(os.path.join(src_dir, f))
    for orig_key, train_key in mapping.items():
        if key_to_file[orig_key] != f:
            continue
        w = tensors[orig_key]
        delta = delta_of(train_key)
        assert w.shape == delta.shape, "形が違う: %s" % orig_key
        tensors[orig_key] = (w.float() + delta).to(w.dtype).contiguous()
        del w, delta
        n_written += 1
    save_file(tensors, os.path.join(save_dir, f), metadata={"format": "pt"})
    del tensors
    trim_memory()
assert n_written == len(mapping)

params = {"data_dir": DATA_DIR, "base_model": BASE_MODEL, "base_revision": BASE_REVISION, "smoke_test": SMOKE_TEST,
          "max_seq_len": MAX_SEQ_LEN, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": LORA_DROPOUT,
          "lora_targets": leaf_names, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
          "warmup_ratio": WARMUP_RATIO, "epochs": EPOCHS, "grad_accum": GRAD_ACCUM, "seed": FT_SEED,
          "n_train": len(train_examples), "n_valid": len(valid_examples), "n_eval_gen": N_EVAL_GEN,
          "n_updated_weights": n_written, "max_delta": max_delta, "n_updates": n_updates, "n_skipped": n_skipped,
          "stopped_by_time": stopped, "with_evidence": WITH_EVIDENCE, "max_new_tokens": MAX_NEW_TOKENS, "len_bucket": LEN_BUCKET,
          "task": TASK, "title_read_k": TITLE_READ_K if TASK == "title" else None,
          "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                       "transformers": transformers.__version__, "peft": peft.__version__}}
with open(os.path.join(save_dir, "train_log.json"), "w", encoding="utf-8") as f:
    json.dump({"params": params, "history": history}, f, ensure_ascii=False, indent=2)
print("[gen-train] メモリ: 使用 %.1f GB / 空き %.1f GB(保存のあと)" % ram_gb())
print("[gen-train] 保存した: %s(置き換えた重み %d 個、元との差の確認 %.5f、LoRA の差分の最大 %.5f)"
      % (save_dir, n_written, diff, max_delta))
print("[gen-train] 完了: valid 損失 %.4f → %.4f、EM %s → %s、chunk %s → %s、JSON %s"
      % (history[0]["valid_loss"], history[-1]["valid_loss"], fmt(history[0]["em"]), fmt(history[-1]["em"]),
         fmt(history[0]["chunk"]), fmt(history[-1]["chunk"]), fmt(history[-1]["json_ok"])))
for ckpt_file in (CKPT_PATH, CKPT_DRIVE):
    if os.path.isfile(ckpt_file):
        os.remove(ckpt_file)      # 保存まで終わったので、途中経過のファイルは消す(Drive の写しはゴミ箱に入る)

# Drive への書き込みは裏で続くので、終わるまで待ってから「削除してよい」と出す
# (gen001 では、保存の直後にランタイムを削除したため、Drive に重みのファイルが届いていなかった疑いがある)
for f in sorted(os.listdir(save_dir)):
    print("[gen-train] 保存したファイル: %s %.1f MB" % (f, os.path.getsize(os.path.join(save_dir, f)) / 1e6))
drive.flush_and_unmount()
print("[gen-train] Drive への書き込みが終わった。ランタイムを削除してよい")

# ---- ここまで ----
