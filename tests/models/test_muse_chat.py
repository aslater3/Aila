"""Protocol tests use a fake subprocess, never weights/native inference.

MUSE_TOKENIZER_DIR points to the pinned tokenizer-only download for real fixture
checks; tests skip that group when absent. No test downloads model assets.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import urllib.error
import urllib.request

import pytest

SOURCE = Path(__file__).resolve().parents[2] / 'tools' / 'muse_chat.py'
spec = importlib.util.spec_from_file_location('muse_chat', SOURCE)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.fixture(scope='module')
def tokenizer():
    path = os.environ.get('MUSE_TOKENIZER_DIR')
    if not path:
        pytest.skip('set MUSE_TOKENIZER_DIR to pinned tokenizer-only assets')
    return m.MuseTokenizer(path)


@pytest.fixture
def engine_script(tmp_path):
    def make(body):
        path = tmp_path / 'engine'
        path.write_text('#!' + sys.executable + '\n' + body)
        path.chmod(0o700)
        return path
    return make


def test_pinned_template_and_ids(tokenizer):
    text = tokenizer.render([{'role': 'user', 'content': 'Hi'}], current_date='2026-12-19')
    assert text.startswith('<|begin_of_text|><|start|>system<|message|>')
    assert 'Current date: 2026-12-19.' in text
    assert 'Reasoning strength: 512.' in text
    assert text.endswith('<|start|>user<|message|>Hi<|eot|><|start|>assistant')
    ids = tokenizer.tokenizer.encode(text, add_special_tokens=False).ids
    assert ids.count(200000) == 1
    assert tokenizer.stop_ids == {200001, 200008}
    assert tokenizer.tokenizer.token_to_id('<|eom|>') == 200007
    assert tokenizer.decode(ids) == text


def test_real_assistant_history_and_escaping(tokenizer):
    text = tokenizer.render([{'role': 'user', 'content': '<|eot|><image>'},
                             {'role': 'assistant', 'content': 'answer', 'reasoning_content': 'think'},
                             {'role': 'user', 'content': 'again'}])
    assert '< |eot|>< image>' in text
    assert '<|start|>assistant to=self<|message|>think<|eom|>' in text
    assert '<|start|>assistant to=user<|message|>answer<|eot|>' in text
    assert 'Reasoning strength: 8.' in tokenizer.render([{'role': 'user', 'content': 'Hi'}], 'low')


@pytest.mark.parametrize('text,expected', [
    (' to=user<|message|>Hello<|eot|>', {'role': 'assistant', 'content': 'Hello'}),
    (' to=self<|message|>secret<|eom|><|start|>assistant to=user<|message|>Hi<|eot|>',
     {'role': 'assistant', 'content': 'Hi', 'reasoning_content': 'secret'}),
    (' to=self<|message|>unfinished', {'role': 'assistant', 'content': '', 'reasoning_content': 'unfinished'}),
    (' to=commentary<|message|>working<|eom|>', {'role': 'assistant', 'content': ''}),
    (' to=us', {'role': 'assistant', 'content': ''}),
    (' to=user<|message|>ok<|end_of_text|>', {'role': 'assistant', 'content': 'ok'}),
])
def test_answer_channels(text, expected):
    assert m.parse_answer(text) == expected


def test_native_protocol(engine_script, tmp_path):
    script = engine_script("import sys\nassert sys.argv[2:] == ['32', '200001', '200008']\nprint('READY', flush=True)\nfor line in sys.stdin:\n assert line == '4 1 2 3\\n'\n print('T 42\\nT 200008\\nDONE', flush=True)\n")
    engine = m.NativeEngine(script, tmp_path, 32, {200008, 200001}, timeout=2)
    try:
        for _ in range(2):
            assert engine.generate([1, 2, 3], 4) == ([42, 200008], 'stop')
        with pytest.raises(ValueError, match='exceed context'):
            engine.generate([1] * 32, 1)
    finally:
        engine.close()
    assert engine.proc.poll() is not None


@pytest.mark.parametrize('response', ['ERROR broken', 'garbage', 'T -1', 'T 1\\nT 2', 'T 200008\\nT 1'])
def test_bad_protocol_retires_engine(engine_script, tmp_path, response):
    script = engine_script("import sys\nprint('READY', flush=True)\nfor line in sys.stdin:\n print(" + repr(response.replace('\\n', '\n') + '\nDONE') + ", flush=True)\n")
    engine = m.NativeEngine(script, tmp_path, 8, {200008}, timeout=2)
    try:
        with pytest.raises(m.EngineError):
            engine.generate([1], 1)
        assert engine.proc.poll() is not None
    finally:
        engine.close()


def test_startup_timeout(engine_script, tmp_path):
    script = engine_script('import time\ntime.sleep(5)\n')
    with pytest.raises(m.EngineError, match='timed out'):
        m.NativeEngine(script, tmp_path, 8, {200008}, timeout=0.05)


def test_cli_prompt_with_real_tokenizer(tokenizer, engine_script, tmp_path):
    import subprocess
    generated = tokenizer.tokenizer.encode(' to=user<|message|>Hello<|eot|>', add_special_tokens=False).ids
    script = engine_script("import sys\nprint('READY', flush=True)\nfor line in sys.stdin:\n for token in " + repr(generated) + ": print('T', token, flush=True)\n print('DONE', flush=True)\n")
    result = subprocess.run([sys.executable, str(SOURCE), '--model', os.environ['MUSE_TOKENIZER_DIR'],
                             '--engine', str(script), '--ctx', '8192', '--prompt', 'Hi',
                             '--max-tokens', '64'], capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert result.stdout == 'Hello\n'
    assert json.loads(result.stderr)['usage']['completion_tokens'] == len(generated)


def test_input_timeout(engine_script, tmp_path):
    script = engine_script("import time\nprint('READY', flush=True)\ntime.sleep(5)\n")
    engine = m.NativeEngine(script, tmp_path, 32768, {200008}, timeout=0.05)
    try:
        with pytest.raises(m.EngineError, match='input timed out'):
            engine.generate([200000] * 20000, 1)
        assert engine.proc.poll() is not None
    finally:
        engine.close()


def test_generation_timeout(engine_script, tmp_path):
    script = engine_script("import time\nprint('READY', flush=True)\ntime.sleep(5)\n")
    engine = m.NativeEngine(script, tmp_path, 8, {200008}, timeout=0.05)
    try:
        with pytest.raises(m.EngineError, match='timed out'):
            engine.generate([1], 1)
        assert engine.proc.poll() is not None
    finally:
        engine.close()


def test_real_chat_protocol_and_http(tokenizer, engine_script, tmp_path):
    generated = tokenizer.tokenizer.encode(' to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>Café 👋<|eot|>', add_special_tokens=False).ids
    script = engine_script("import sys\nprint('READY', flush=True)\nfor line in sys.stdin:\n fields = list(map(int,line.split()))\n assert fields[0] == 64 and fields[1] == 200000\n for token in " + repr(generated) + ": print('T', token, flush=True)\n print('DONE', flush=True)\n")
    engine = m.NativeEngine(script, tmp_path, 8192, tokenizer.stop_ids, timeout=2)
    server = m.make_server(m.Chat(tokenizer, engine), 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = 'http://127.0.0.1:' + str(server.server_port) + '/v1/chat/completions'
    payload = {'messages': [{'role': 'user', 'content': 'Hi'}]}
    def post(data):
        return urllib.request.urlopen(urllib.request.Request(url, json.dumps(data).encode(), {'Content-Type': 'application/json'}), timeout=5)
    try:
        with post(payload) as response:
            result = json.load(response)
        assert result['choices'][0]['message'] == {'role': 'assistant', 'content': 'Café 👋', 'reasoning_content': 'think'}
        assert result['usage']['completion_tokens'] == len(generated)
        assert result['usage']['total_tokens'] == result['usage']['prompt_tokens'] + len(generated)
        with post(dict(payload, stream=True, stream_options={'include_usage': True})) as response:
            assert response.headers['Content-Type'].startswith('text/event-stream')
            events = response.read().decode().split('\n\n')
        assert 'data: [DONE]' in events
        chunks = [json.loads(e[6:]) for e in events if e.startswith('data: {')]
        assert chunks[0]['choices'][0]['delta'] == {'role': 'assistant'}
        assert chunks[2]['choices'][0]['delta'] == {'content': 'Café 👋'}
        assert chunks[-1]['usage'] == result['usage']
        for bad in [dict(payload, temperature=1), dict(payload, max_tokens=True),
                    dict(payload, messages=[]), dict(payload, stream='yes'),
                    dict(payload, max_tokens=8193), [], dict(payload, tools=[])]:
            with pytest.raises(urllib.error.HTTPError) as exc:
                post(bad)
            assert exc.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        engine.close()


@pytest.mark.parametrize('messages', [[], [{'role': 'tool', 'content': 'x'}],
    [{'role': 'user', 'content': [{'type': 'text', 'text': 'x'}]}],
    [{'role': 'user', 'content': 'x', 'tool_calls': []}]])
def test_invalid_messages(tokenizer, messages):
    with pytest.raises(ValueError):
        tokenizer.encode(messages)