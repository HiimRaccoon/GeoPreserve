import json
import os
from pathlib import Path
import subprocess
import sys


def cli(*arguments):
    return subprocess.run(
        [sys.executable, "-m", "geocera.cli", *map(str, arguments)],
        text=True, capture_output=True, encoding="utf-8",
    )


def test_P07_P08_cli_rejects_missing_stage0_before_inference(tmp_path):
    for command in ("segment", "depth", "embed-train", "prototypes", "score", "verify-shared"):
        result = cli(command, "--help")
        assert result.returncode == 0
        assert "--stage0" in result.stdout
    result = cli("segment", "--config", "configs/base.json", "--stage0", tmp_path, "--out", tmp_path,
                 "--dataset", tmp_path, "--model-index", tmp_path / "index",
                 "--model-lock", tmp_path / "lock")
    assert result.returncode == 1
    assert "artifact" in result.stderr.lower()


def test_P01_help_and_config_without_gpu_import(tmp_path):
    help_result = cli("--help")
    assert help_result.returncode == 0, help_result.stderr
    assert "config" in help_result.stdout
    result = cli("config", "--config", "configs/base.json")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["scientific"]["root_seed"] == 42
    bad = tmp_path / "config.json"
    bad.write_text('{"schema_version":77}')
    assert cli("config", "--config", bad).returncode != 0
    script = "import sys; from geocera.cli import main; main(['config','--config','configs/base.json']); assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", script], capture_output=True).returncode == 0


def test_P02_config_cost_record(tmp_path):
    first = cli('config', '--config', 'configs/base.json', '--cost-dir', tmp_path, '--attempt', 1)
    second = cli('config', '--config', 'configs/base.json', '--cost-dir', tmp_path, '--attempt', 2)
    assert first.returncode == second.returncode == 0
    assert json.loads(first.stdout)['fingerprint'] == json.loads(second.stdout)['fingerprint']
    reports = [json.loads(path.read_text()) for path in tmp_path.glob('*.json')]
    assert {row['attempt'] for row in reports} == {1, 2}
    broken = cli('config', '--config', 'missing.json', '--cost-dir', tmp_path)
    assert broken.returncode != 0
    assert any(json.loads(path.read_text())['status'] == 'failed' for path in tmp_path.glob('*.json'))


def test_P05_submit_dry_run_validates_without_opening_registry(tmp_path):
    request = tmp_path / 'request.json'
    registry = tmp_path / 'unused.sqlite'
    job = dict(task_id='smoke', config_hash='a', code_hash='b', input_hashes={},
               argv=['python', 'a folder/smoke.py'], work_dir=str(tmp_path), log_dir=str(tmp_path),
               account='uit', partition='normal', qos='mig1-18', gres='gpu:1g.18gb:1',
               cpus=2, memory_mib=1024, seconds=60, qos_limit=7200)
    request.write_text(json.dumps(job))
    result = cli('submit', '--request', request, '--registry', registry, '--dry-run')
    assert result.returncode == 0, result.stderr
    assert 'a folder/smoke.py' in result.stdout
    assert not registry.exists()
    job['seconds'] = 259201
    request.write_text(json.dumps(job))
    assert cli('submit', '--request', request, '--registry', registry, '--dry-run').returncode != 0


def test_P06_verified_cache_rejects_stale_revision_or_replaced_weights(tmp_path):
    import hashlib
    weights = tmp_path / 'model.safetensors'
    weights.write_bytes(b'weights')
    index = tmp_path / 'model-index.json'
    row = dict(model_id='facebook/dinov3-vitb16-pretrain-lvd1689m', status='ready',
               path=str(tmp_path), revision='1'*40,
               files={weights.name: hashlib.sha256(b'weights').hexdigest()})
    index.write_text(json.dumps({'dinov3': row}))
    argv = ('verify-model-cache', '--config', 'configs/base.json', '--index', index, 'dinov3')
    assert cli(*argv).returncode == 0
    row['revision'] = 'main'
    index.write_text(json.dumps({'dinov3': row}))
    assert cli(*argv).returncode != 0
    row['revision'] = '1'*40
    index.write_text(json.dumps({'dinov3': row}))
    weights.write_bytes(b'replaced')
    assert cli(*argv).returncode != 0
