// Regression checks for TASK 005 (T4-01/T4-02):
// - training must reject datasets that yield zero training windows
// - resume must reject "complete" checkpoints that have no optimizer progress
// Existing successful train/resume behavior remains the control.
#define main gpt_cli_main
#include "../src/gpt.cpp"
#undef main

#include <cstdio>
#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

static bool write_text(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(s.data(), (std::streamsize)s.size());
    return f.good();
}

static size_t file_size_or_zero(const fs::path& p) {
    std::error_code ec;
    auto n = fs::file_size(p, ec);
    return ec ? 0 : (size_t)n;
}

int main() {
    int fails = 0;
    auto expect = [&](bool cond, const char* name) {
        if (cond) printf("PASS %s\n", name);
        else { printf("FAIL %s\n", name); fails++; }
    };

    const fs::path dir = fs::temp_directory_path() / "shade_gpt_train_window_checks";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    const fs::path empty = dir / "empty.txt";
    const fs::path short_txt = dir / "short.txt";
    const fs::path min_txt = dir / "min.txt";
    const fs::path boundary_txt = dir / "boundary.txt";
    const fs::path ok_txt = dir / "ok.txt";
    const fs::path out_empty = dir / "empty.bin";
    const fs::path out_short = dir / "short.bin";
    const fs::path out_min = dir / "min.bin";
    const fs::path out_boundary = dir / "boundary.bin";
    const fs::path out_ok = dir / "ok.bin";
    const fs::path out_bad_complete = dir / "bad_complete.bin";
    const fs::path out_good_complete = dir / "good_complete.bin";

    expect(write_text(empty, ""), "fixture: empty dataset written");
    // With max_len=4 a valid window needs ctx+1 = 5 encoded tokens.
    // "a b" encodes to BOS + 2 words + EOS = 4 tokens => reject.
    expect(write_text(short_txt, "a b\n"), "fixture: short dataset written (4 tokens)");
    // "a b c" => BOS + 3 words + EOS = 5 tokens => exactly 1 window.
    expect(write_text(min_txt, "a b c\n"), "fixture: minimal dataset written (5 tokens)");
    // "a b c d e" => BOS + 5 words + EOS = 7 tokens. For ctx=4, stride=2:
    // starts i=0 and i=2 are both valid (last valid needs i+seq_len < size => 2+4 < 7).
    // Old off-by-one loop (i+seq_len+1 < size) accepted only i=0.
    expect(write_text(boundary_txt, "a b c d e\n"), "fixture: boundary dataset written (7 tokens)");
    // Enough words to produce training windows for max_len=4.
    expect(write_text(ok_txt,
        "one two three four five six seven eight nine ten "
        "one two three four five six seven eight nine ten\n"),
        "fixture: sufficient dataset written");

    GPTTrainConfig cfg{};
    cfg.dim = 8;
    cfg.blocks = 1;
    cfg.max_len = 4;
    cfg.epochs = 1;
    cfg.max_chars = 2000;
    cfg.batch_size = 1;
    cfg.verbose = false;

    // ---- T4-03: invalid epochs must be rejected before training side effects ----
    {
        const fs::path out_bad_epochs = dir / "bad_epochs.bin";
        GPTTrainConfig bad0 = cfg;
        bad0.epochs = 0;
        std::remove(out_bad_epochs.string().c_str());
        expect(!train_gpt(ok_txt.string(), out_bad_epochs.string(), false, bad0),
               "T4-03: epochs=0 is rejected");
        expect(!fs::exists(out_bad_epochs), "T4-03: epochs=0 does not create checkpoint");

        GPTTrainConfig badneg = cfg;
        badneg.epochs = -1;
        std::remove(out_bad_epochs.string().c_str());
        expect(!train_gpt(ok_txt.string(), out_bad_epochs.string(), false, badneg),
               "T4-03: epochs=-1 is rejected");
        expect(!fs::exists(out_bad_epochs), "T4-03: epochs=-1 does not create checkpoint");

        // Resume path also must reject invalid epochs early (no false 'complete').
        std::remove(out_bad_epochs.string().c_str());
        expect(train_gpt(ok_txt.string(), out_bad_epochs.string(), false, cfg),
               "T4-03 setup: valid checkpoint created for resume-control");
        GPTTrainConfig bad_resume = cfg;
        bad_resume.epochs = 0;
        expect(!train_gpt(ok_txt.string(), out_bad_epochs.string(), true, bad_resume),
               "T4-03: resume with epochs=0 is rejected");
    }

    // ---- T4-06: controlled exception handling (no OOM, test-only hook) ----
    {
        const fs::path out_throw = dir / "throw.bin";
        std::remove(out_throw.string().c_str());
        GPTTrainConfig bad_alloc_cfg = cfg;
        bad_alloc_cfg.test_throw = []() { throw std::bad_alloc(); };
        expect(!train_gpt(ok_txt.string(), out_throw.string(), false, bad_alloc_cfg),
               "T4-06: std::bad_alloc is caught and returns false");
        expect(!fs::exists(out_throw), "T4-06: bad_alloc does not create checkpoint");

        std::remove(out_throw.string().c_str());
        GPTTrainConfig len_cfg = cfg;
        len_cfg.test_throw = []() { throw std::length_error("test length_error"); };
        expect(!train_gpt(ok_txt.string(), out_throw.string(), false, len_cfg),
               "T4-06: std::length_error is caught and returns false");
        expect(!fs::exists(out_throw), "T4-06: length_error does not create checkpoint");
    }

    // ---- T4-01: empty dataset ----
    std::remove(out_empty.string().c_str());
    expect(!train_gpt(empty.string(), out_empty.string(), false, cfg),
           "T4-01: empty dataset is rejected");
    expect(!fs::exists(out_empty), "T4-01: empty dataset does not create checkpoint");

    // ---- T4-01: too short / zero windows ----
    std::remove(out_short.string().c_str());
    expect(!train_gpt(short_txt.string(), out_short.string(), false, cfg),
           "T4-01: too-short dataset is rejected");
    expect(!fs::exists(out_short), "T4-01: too-short dataset does not create checkpoint");

    // ---- T4-05: exact-minimum dataset (ctx+1 tokens) must produce 1 window ----
    {
        std::remove(out_min.string().c_str());
        int windows = 0;
        GPTTrainConfig min_cfg = cfg;
        min_cfg.observed_windows = &windows;
        expect(train_gpt(min_txt.string(), out_min.string(), false, min_cfg),
               "T4-05: exact-minimum dataset (ctx+1 tokens) is accepted");
        expect(windows == 1, "T4-05: exact-minimum dataset produces exactly 1 training window");
        expect(fs::exists(out_min), "T4-05: exact-minimum dataset writes checkpoint");
    }

    // ---- T4-05: boundary window (old off-by-one dropped last valid start) ----
    {
        std::remove(out_boundary.string().c_str());
        int windows = 0;
        GPTTrainConfig bcfg2 = cfg;
        bcfg2.observed_windows = &windows;
        expect(train_gpt(boundary_txt.string(), out_boundary.string(), false, bcfg2),
               "T4-05: boundary dataset is accepted");
        // 7 tokens, ctx=4, stride=2 => starts 0 and 2 (both valid: i+seq_len < size).
        expect(windows == 2, "T4-05: boundary dataset produces 2 training windows (includes last valid start)");
    }

    // ---- Control: normal training still works ----
    std::remove(out_ok.string().c_str());
    expect(train_gpt(ok_txt.string(), out_ok.string(), false, cfg),
           "control: sufficient dataset trains successfully");
    expect(fs::exists(out_ok) && file_size_or_zero(out_ok) > 0,
           "control: sufficient dataset writes checkpoint");

    GPTConfig rcfg{}; Tokenizer rtok; std::vector<Tensor> rweights; GPTResume rres;
    bool rok = read_gpt_checkpoint(out_ok.string(), rcfg, rtok, rweights,
                                   Tokenizer::MAX_BYTES, &rres);
    expect(rok, "control: checkpoint readable");
    if (rok) {
        expect(rres.epoch == cfg.epochs && rres.has_opt && rres.t > 0,
               "control: checkpoint has completed epoch and optimizer progress");
        expect(rres.m.size() == rweights.size() && rres.v.size() == rweights.size(),
               "control: optimizer moments present");
    }

    // ---- T4-02: crafted "complete" checkpoint with no optimizer progress ----
    // This models the artifact T4-01 could publish: epoch == epochs, t == 0.
    // save_gpt accepts it (t==0 is storable); resume must reject it.
    {
        GPT gpt(rcfg.vocab, rcfg.dim, rcfg.blocks, rcfg.max_len);
        auto params = gpt.params();
        GPTResume bad{};
        bad.epoch = cfg.epochs;
        bad.rand_seed = 42;
        bad.rand_calls = 0;
        bad.has_opt = true;
        bad.t = 0;
        bad.batch_size = cfg.batch_size;
        bad.m.reserve(params.size());
        bad.v.reserve(params.size());
        for (auto* p : params) {
            bad.m.emplace_back(p->rows, p->cols, 0.0f);
            bad.v.emplace_back(p->rows, p->cols, 0.0f);
        }
        expect(save_gpt(out_bad_complete.string(), gpt, rtok, &bad),
               "T4-02 setup: crafted complete/t=0 checkpoint is storable");

        GPTConfig bcfg{}; Tokenizer btok; std::vector<Tensor> bweights; GPTResume bres;
        expect(read_gpt_checkpoint(out_bad_complete.string(), bcfg, btok, bweights,
                                   Tokenizer::MAX_BYTES, &bres) &&
               bres.epoch == cfg.epochs && bres.t == 0 && bres.has_opt,
               "T4-02 setup: crafted checkpoint reads back as complete/t=0");

        expect(!train_gpt(ok_txt.string(), out_bad_complete.string(), true, cfg),
               "T4-02: resume rejects complete checkpoint with no optimizer progress");
    }

    // ---- T4-02 control: legitimate completed checkpoint is accepted ----
    std::remove(out_good_complete.string().c_str());
    expect(train_gpt(ok_txt.string(), out_good_complete.string(), false, cfg),
           "T4-02 control: complete checkpoint created");
    expect(train_gpt(ok_txt.string(), out_good_complete.string(), true, cfg),
           "T4-02 control: legitimate complete checkpoint is accepted");

    // ---- T4-04: epochs are configurable; resume can continue past prior target ----
    {
        const fs::path out_epochs = dir / "epochs.bin";
        std::remove(out_epochs.string().c_str());
        GPTTrainConfig e1 = cfg;
        e1.epochs = 1;
        expect(train_gpt(ok_txt.string(), out_epochs.string(), false, e1),
               "T4-04: train with --epochs-equivalent cfg.epochs=1 succeeds");
        GPTConfig ecfg{}; Tokenizer etok; std::vector<Tensor> ew; GPTResume eres;
        expect(read_gpt_checkpoint(out_epochs.string(), ecfg, etok, ew,
                                   Tokenizer::MAX_BYTES, &eres) && eres.epoch == 1,
               "T4-04: checkpoint stores epoch 1 after 1-epoch run");

        GPTTrainConfig e2 = cfg;
        e2.epochs = 2;
        expect(train_gpt(ok_txt.string(), out_epochs.string(), true, e2),
               "T4-04: resume with larger epochs target continues past previous completion");
        GPTConfig ecfg2{}; Tokenizer etok2; std::vector<Tensor> ew2; GPTResume eres2;
        expect(read_gpt_checkpoint(out_epochs.string(), ecfg2, etok2, ew2,
                                   Tokenizer::MAX_BYTES, &eres2) && eres2.epoch == 2 && eres2.has_opt && eres2.t > 0,
               "T4-04: resumed checkpoint reaches epoch 2 with optimizer state");

        // Default remains 12 when not overridden.
        GPTTrainConfig def{};
        expect(def.epochs == 12, "T4-04: default GPTTrainConfig.epochs remains 12");
    }

    if (fails) {
        printf("FAILED: %d\n", fails);
        return 1;
    }
    printf("All train-window checks passed.\n");
    return 0;
}
