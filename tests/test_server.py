"""Pure functions of qwen_colab_server.py: GPU layer split, speed line, crash-log excerpt, tailnet names,
log timestamps and rotation.

Run: pip install pytest && pytest
"""
import importlib.util
import sys
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "qwen_colab_server.py"
spec = importlib.util.spec_from_file_location("qwen_colab_server", SCRIPT)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

T4 = dict(name="Tesla T4", vram=15360 * 2**20, cc="75")


def test_single_gpu_has_no_split():
    assert server.tensor_split([T4], mtp=True, ub=1024) is None


def test_last_gpu_gets_fewer_layers():
    first, last = map(float, server.tensor_split([T4, T4], mtp=True, ub=1024).split(","))
    assert last < first


def test_mtp_and_bigger_batches_shrink_the_last_gpu_share():
    def last_share(mtp, ub):
        return float(server.tensor_split([T4, T4], mtp=mtp, ub=ub).split(",")[-1])
    assert last_share(False, 1024) > last_share(True, 1024) > last_share(True, 2048)


def test_speed_line_from_llama_server_timings():
    data = {"timings": {"prompt_per_second": 241.7, "predicted_per_second": 12.94,
                        "draft_n": 96, "draft_n_accepted": 71}}
    assert server.speed_text(data, 17.3) == (
        "prompt 242 tok/s, generation 12.9 tok/s (MTP accepted 71 of 96 drafted tokens)")


def test_speed_line_from_usage_only():
    data = {"usage": {"prompt_tokens": 1412, "completion_tokens": 128}}
    assert server.speed_text(data, 3.14).startswith("1412 prompt + 128 generated tokens in 3.1 s")


def test_no_speed_line_without_numbers():
    assert server.speed_text({}, 1.0) is None


@pytest.fixture
def crash_log(tmp_path):
    log = tmp_path / "llama-server.log"
    log.write_text(
        "srv  update_slots: prompt processing progress, n_tokens = 2048\n"
        "E CUDA error: out of memory\n"
        "E   current device: 1, in function cublas_handle at common.cuh:1509\n"
        "/bin/libggml-base.so.1(ggml_abort+0x15b)[0x7c1ca89fd36b]\n"
        "/bin/libggml-cuda.so(+0x32fd55)[0x7c1c9284ed55]\n"
        "/usr/lib/x86_64-linux-gnu/libc.so.6(__libc_start_main+0x8b)[0x7c1ca984e28b]\n")
    return log


def test_log_excerpt_shows_the_error_not_only_the_backtrace(crash_log):
    excerpt = server.log_excerpt(crash_log)
    assert "CUDA error: out of memory" in excerpt
    assert "current device: 1" in excerpt


def test_log_excerpt_without_errors_is_the_tail(tmp_path):
    log = tmp_path / "ok.log"
    log.write_text("".join(f"line {i}\n" for i in range(40)))
    assert server.log_excerpt(log, n=3) == "line 37\nline 38\nline 39\n"


@pytest.mark.parametrize("names, label", [(["Tesla T4"], "t4"), (["Tesla T4", "Tesla T4"], "2xt4"),
                                          (["NVIDIA A100-SXM4-40GB"], "a100"), (["NVIDIA L4"], "l4"),
                                          (["Tesla P100-PCIE-16GB"], "p100")])
def test_gpu_label(names, label):
    assert server.gpu_label([dict(T4, name=n) for n in names]) == label


def test_node_name_is_a_valid_tailnet_hostname():
    name = server.node_name("2xt4")
    assert name == f"qwen-{server.PLATFORM}-2xt4"
    assert all(c.isalnum() or c == "-" for c in name) and name == name.lower()


def test_log_excerpt_skips_the_backtrace_in_a_stamped_log(tmp_path):
    log = tmp_path / "llama-server.log"
    log.write_text("".join(f"2026-12-04T13:11:26.{i:03d}Z {line}\n" for i, line in enumerate([
        "I slot launch_slot_: id  0 | task 7 | processing task",
        "E CUDA error: out of memory",
        "/bin/libggml-base.so.1(ggml_abort+0x15b)[0x7c1ca89fd36b]",
        "/usr/lib/x86_64-linux-gnu/libc.so.6(__libc_start_main+0x8b)[0x7c1ca984e28b]"])))
    excerpt = server.log_excerpt(log)
    assert "CUDA error: out of memory" in excerpt
    assert excerpt.rstrip().endswith("[0x7c1ca984e28b]")       # the error is the hit, not a frame line


def test_now_is_utc_with_milliseconds():
    assert server.STAMP.match(server.now() + " ")


def test_popen_stamped_prefixes_each_line(tmp_path):
    log = tmp_path / "out.log"
    proc = server.popen_stamped([sys.executable, "-c", "print('one'); print('two')"], log)
    proc.wait()
    for _ in range(50):                            # the copying thread finishes just after the child
        lines = log.read_text().splitlines()
        if len(lines) == 2:
            break
        time.sleep(0.05)
    assert [server.STAMP.sub("", line) for line in lines] == ["one", "two"]
    assert all(server.STAMP.match(line) for line in lines)


def test_rotate_leaves_small_logs_alone(tmp_path):
    log = tmp_path / "a.log"
    log.write_text("x" * 10)
    assert not server.rotate(log, max_bytes=100)
    assert not (tmp_path / "a.log.1").exists()


def test_rotate_keeps_the_writer_going_and_drops_the_oldest(tmp_path):
    log = tmp_path / "a.log"
    writer = open(log, "ab")                       # like a running server's log handle
    for n in range(4):
        writer.write(f"round {n}\n".encode() * 20); writer.flush()
        assert server.rotate(log, max_bytes=100, keep=2)
    writer.write(b"after\n"); writer.flush()
    assert log.read_bytes() == b"after\n"         # truncated in place, writer appends at the new end
    assert (tmp_path / "a.log.1").read_text().startswith("round 3")
    assert (tmp_path / "a.log.2").read_text().startswith("round 2")
    assert not (tmp_path / "a.log.3").exists()


def test_fetch_creates_the_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOG_DIR", tmp_path)          # sh() logs the command
    src = tmp_path / "src.txt"
    src.write_text("data")
    dest = tmp_path / "bin" / "tool.tgz"                     # bin/ doesn't exist yet
    server.fetch(src.as_uri(), dest)
    assert dest.read_text() == "data"


def test_a_failed_tailscale_install_leaves_the_server_running(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOG_DIR", tmp_path)
    monkeypatch.setattr(server, "secret", lambda name: "tskey-test")
    def broken():
        raise server.subprocess.CalledProcessError(23, ["curl"])
    monkeypatch.setattr(server, "install_tailscale", broken)
    assert server.start_tailnet("qwen-test") == (None, None)
    assert "could not install Tailscale" in (tmp_path / "supervisor.log").read_text()


def test_kaggle_never_starts_tailscale(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LOG_DIR", tmp_path)
    monkeypatch.setattr(server, "PLATFORM", "kaggle")
    monkeypatch.setattr(server, "secret", lambda name: "tskey-test")
    monkeypatch.setattr(server, "install_tailscale", lambda: pytest.fail("must not install Tailscale"))
    assert server.start_tailnet("qwen-kaggle-2xt4") == (None, None)


def test_banner_for_a_server_on_the_tailnet_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(server, "LOG_DIR", tmp_path)
    monkeypatch.setattr(server, "secret", lambda name: "x")
    server.banner(None, dict(ctx=49152, mtp=True), dict(quant="IQ3_XS", name="qwen-colab-t4"),
                  "http://100.1.2.3:8091")
    out = capsys.readouterr().out
    assert "tailnet only" in out and "curl http://100.1.2.3:8091/v1/models" in out and "None" not in out


def test_a_server_on_the_tailnet_leaves_ngrok_alone(tmp_path, monkeypatch):
    class Proc:
        returncode = None
        def poll(self):
            return None
    monkeypatch.setattr(server, "LOG_DIR", tmp_path)
    monkeypatch.setattr(server, "secret", lambda name: "x")
    monkeypatch.setattr(server, "up", lambda srv, timeout: True)
    monkeypatch.setattr(server, "start_tailnet", lambda name: (Proc(), "http://100.1.2.3:8091"))
    monkeypatch.setattr(server, "start_tunnel", lambda *a: pytest.fail("must not open ngrok"))
    monkeypatch.setattr(server, "public_ok", lambda url: pytest.fail("no public URL to check"))
    monkeypatch.setattr(server, "status_line", lambda *a: "status")
    ticks = iter(range(3))
    def sleep(_):
        if next(ticks) == 2:
            raise KeyboardInterrupt                        # stop supervising after a few rounds
    monkeypatch.setattr(server.time, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        server.serve(lambda a: Proc(), [dict(ctx=49152, mtp=True)],
                     dict(quant="IQ3_XS", name="qwen-colab-t4"), tmp_path / "llama-server.log")
    assert "ngrok URL is left for a Kaggle server" in (tmp_path / "supervisor.log").read_text()


# ----------------------------- llama.cpp build, batch, self-test ------------------

def _tarball(path, files):
    import io, tarfile
    with tarfile.open(path, "w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo("./" + name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))


@pytest.fixture
def llama_env(tmp_path, monkeypatch):
    """install_llama with fetch() serving tarballs from `available` (url part -> files) and a GPU that every
    llama-server sees; returns the list of fetched URLs."""
    monkeypatch.setattr(server, "LOG_DIR", tmp_path)
    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.setattr(server, "NATIVE", False)
    fetched, available = [], {}
    def fetch(url, dest):
        fetched.append(url)
        for part, files in available.items():
            if part in url:
                _tarball(dest, files)
                return
        raise server.subprocess.CalledProcessError(22, ["curl", url])      # 404
    monkeypatch.setattr(server, "fetch", fetch)
    monkeypatch.setattr(server, "sees_gpu", lambda srv, ld: srv.exists())
    return fetched, available


def test_a_t4_gets_the_native_build(llama_env, tmp_path):
    fetched, available = llama_env
    available.update({"-native-linux": {"llama-server": b"native", "libggml-cuda.so": b"x"},
                      "cudart-llama": {"libcudart.so.12": b"rt"}})
    srv, ld = server.install_llama("75")
    assert srv == tmp_path / "bin" / f"{server.LLAMA_TAG}-native" / "llama-server" and srv.read_bytes() == b"native"
    assert (srv.parent / "libcudart.so.12").exists() and server.NATIVE
    assert fetched[0].startswith(server.PREBUILT) and not any("bin-ubuntu-cuda" in u and "cudart" not in u for u in fetched)


def test_without_the_native_release_the_official_build_is_used(llama_env, tmp_path):
    fetched, available = llama_env
    available.update({"bin-ubuntu-cuda-12.8-x64.tar.gz": {"llama-server": b"official"}})   # no -native release
    srv, _ = server.install_llama("75")
    assert srv.read_bytes() == b"official" and not server.NATIVE
    assert not (tmp_path / "bin" / f"{server.LLAMA_TAG}-native").exists()                # no half build kept
    assert "official build" in (tmp_path / "supervisor.log").read_text()


def test_a_gpu_with_native_official_code_skips_the_native_build(llama_env):
    fetched, available = llama_env
    available.update({"bin-ubuntu-cuda-12.8-x64.tar.gz": {"llama-server": b"official"}})
    server.install_llama("89")                                                           # L4
    assert not any(u.startswith(server.PREBUILT) for u in fetched)


def test_multi_gpu_batches_several_ubatches_so_both_gpus_work():
    one = server.server_cmd("s", "m", 49152, True, 2048)
    two = server.server_cmd("s", "m", 131072, True, 2048, ts="15.2,11.5")
    assert one[one.index("-b") + 1] == "2048" and two[two.index("-b") + 1] == "8192"



@pytest.mark.parametrize("ram_gb, by_hand, dio", [(12.7, None, True), (29, None, False), (12.7, "mmap", False)])
def test_model_read_straight_from_disk_only_when_ram_cannot_cache_it(tmp_path, monkeypatch, ram_gb, by_hand, dio):
    model = tmp_path / "m.gguf"
    with open(model, "wb") as f:
        f.truncate(int(12.8e9))                                     # sparse: no disk used
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal:       {int(ram_gb * 2**20)} kB\nMemFree:  1 kB\n")
    monkeypatch.setattr(server, "PROF", server.MODELS["27b"])      # the dense profile; Qwen4 always memory-maps
    monkeypatch.delenv("LLAMA_ARG_LOAD_MODE", raising=False)
    if by_hand:
        monkeypatch.setenv("LLAMA_ARG_LOAD_MODE", by_hand)
    assert server.direct_read(model, meminfo) is dio
    cmd = server.server_cmd("s", "m", 49152, True, 1024, dio=dio)
    assert ("--load-mode" in cmd) is dio and (not dio or cmd[cmd.index("--load-mode") + 1] == "dio")
    assert server.direct_read(tmp_path / "missing", meminfo) is False

@pytest.mark.parametrize("native, requests", [(True, 1), (False, 2)])
def test_self_test_needs_one_request_when_nothing_is_compiled(monkeypatch, native, requests):
    import io, json
    monkeypatch.setattr(server, "NATIVE", native)
    monkeypatch.setattr(server.time, "sleep", lambda s: None)
    sent = []
    def urlopen(req, timeout):
        sent.append(req)
        return io.BytesIO(json.dumps({"timings": {"prompt_per_second": 240, "predicted_per_second": 10}}).encode())
    monkeypatch.setattr(server.urllib.request, "urlopen", urlopen)
    class Proc:
        def poll(self):
            return None
    assert server.self_test(Proc()) and len(sent) == requests


def test_pipeline_note_reads_the_last_attempt(tmp_path):
    log = tmp_path / "llama-server.log"
    log.write_text("W sched_reserve: compute buffer allocation failed, retrying without pipeline parallelism\n")
    assert "one GPU at a time" in server.pipeline_note(log)
    with open(log, "a") as f:
        f.write("I sched_reserve: pipeline parallelism enabled\n")                     # a later start
    assert "both GPUs" in server.pipeline_note(log)
    assert server.pipeline_note(tmp_path / "none.log") is None


# ----------------------------- Qwen4 profiles (UD-IQ2_XXS is the standard) ---------------------------

def test_preset_with_shards_downloads_every_shard():
    p = server._preset("u/R", "dir/sub/Qwen4-X-Q3_K_M-00001-of-00003.gguf")
    assert (p["subdir"], p["first"], p["quant"]) == ("dir/sub", "Qwen4-X-Q3_K_M-00001-of-00003.gguf", "Qwen4-X-Q3_K_M")
    assert p["include"] == ["dir/sub/Qwen4-X-Q3_K_M-*-of-*.gguf"]
    assert p["gpu_gb"] == 11.9 and p["temp"] == 1.0 and p["ot"] == "per_layer_token_embd=CPU"


def test_preset_single_file_and_the_two_candidates():
    p = server._preset("u/R", "model-IQ2_XXS.gguf")
    assert p["subdir"] == "" and p["include"] == ["model-IQ2_XXS.gguf"] and p["quant"] == "model-IQ2_XXS"
    assert server.MODELS["huihui"]["include"] == ["unsloth/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-*-of-*.gguf"]
    assert server.MODELS["atomic"]["first"].endswith("v6-IQ2_XXS-GSQ.gguf")


@pytest.fixture
def qwen4(monkeypatch):
    monkeypatch.setattr(server, "PROF", server.MODELS["huihui"])
    monkeypatch.setattr(server, "CTX", 0)
    monkeypatch.setattr(server, "CTX_STEPS", server.PROF["ctx_steps"])
    sizes = {"unsloth/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf": 11.88e9,
             "unsloth/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf": 11.52e9}
    monkeypatch.setattr(server, "model_files", lambda: sizes)
    monkeypatch.setattr(server, "host_ram", lambda: 27e9)
    return server.PROF


@pytest.mark.parametrize("gpus", [[T4], [T4, T4]])
def test_ud_iq2_xxs_fits_one_or_two_t4_without_moving_experts_to_ram(qwen4, gpus):
    p = server.plan_fixed(gpus)
    assert p["ctx"] == 131072 and p["cpu_moe"] == 0
    assert p["dl_size"] == pytest.approx(23.4e9) and len(p["files"]) == 2


def test_a_bigger_quant_spills_experts_to_ram_on_one_t4_but_not_on_two(qwen4, monkeypatch):
    monkeypatch.setitem(qwen4, "gpu_gb", 15.5)
    one, two = server.plan_fixed([T4]), server.plan_fixed([T4, T4])
    assert one["cpu_moe"] > 0 and two["cpu_moe"] == 0
    assert "--n-cpu-moe" in server.server_cmd("s", "m", one["ctx"], True, 1024, cpu_moe=one["cpu_moe"])


def test_a_fixed_ctx_from_the_author_wins_and_an_env_ctx_wins_over_it(qwen4, monkeypatch):
    monkeypatch.setitem(qwen4, "ctx", 65536)
    assert server.plan_fixed([T4])["ctx"] == 65536
    monkeypatch.setattr(server, "CTX", 32768)
    assert server.plan_fixed([T4])["ctx"] == 32768


def test_qwen4_keeps_the_ngram_table_off_the_gpu_and_memory_maps_it(qwen4):
    cmd = server.server_cmd("s", "m", 65536, False, 1024)
    assert cmd[cmd.index("-ot") + 1] == "per_layer_token_embd=CPU"
    assert cmd[cmd.index("--lazy-mode") + 1] == "on" and cmd[cmd.index("--load-mode") + 1] == "mmap"
    assert cmd[cmd.index("--temp") + 1] == "1.0" and "--n-cpu-moe" not in cmd
    assert server.direct_read("m") is False


def test_cache_ram_follows_the_ram(monkeypatch):
    for ram, mb in ((12.7e9, 2048), (20e9, 3072), (27e9, 4096)):
        monkeypatch.setattr(server, "host_ram", lambda r=ram: r)
        assert server.cache_ram_mb() == mb
