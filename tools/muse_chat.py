#!/usr/bin/env python3
"""Text-only Muse frontend; no model runtime other than the native subprocess.

Install: uv pip install --python ~/Aila-local/.variants-env/bin/python 'tokenizers==0.23.3' Jinja2
Run: python tools/muse_chat.py --model ~/Aila-local/Muse/q4 --engine ./AilaMuse \
    --ctx 8192 --prompt 'Hello' --max-tokens 64
Omit --prompt for a REPL (/reset, /quit), or use --port 8080 for a loopback-only
/v1/chat/completions endpoint. SSE is buffered until the bounded native request
completes, then emitted as role/content/reasoning/finish chunks plus [DONE].
Only text chat is supported: sampling, tools, custom stop strings and multimodal
inputs are rejected rather than silently ignored. Native sampling is engine-owned.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

MODEL_ID = 'OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored'
REVISION = 'c3dfca9ffb812d77a89ea5976565de8da79242dc'
MAX_BODY = 1024 * 1024
MAX_CONTEXT = 32768
MAX_OUTPUT = 8192


class GenerationExtension(Extension):
    """HF's generation tags mark spans; they do not change rendered text."""
    tags = {'generation'}

    def parse(self, parser):
        token = next(parser.stream)
        body = parser.parse_statements(['name:endgeneration'], drop_needle=True)
        return nodes.Scope(body).set_lineno(token.lineno)


def fail(message):
    raise ValueError(message)


def integer(value, name, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f'{name} must be an integer in 1..{maximum}')
    return value


class MuseTokenizer:
    def __init__(self, model):
        model = Path(model)
        self.tokenizer = Tokenizer.from_file(str(model / 'tokenizer.json'))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.config = json.loads((model / 'tokenizer_config.json').read_text())
        template_path = model / 'chat_template.jinja'
        template = (template_path.read_text() if template_path.exists()
                    else self.config.get('chat_template'))
        if not isinstance(template, str):
            raise ValueError('model requires chat_template.jinja (or a string chat_template)')
        env = ImmutableSandboxedEnvironment(extensions=[GenerationExtension],
                                            trim_blocks=True, lstrip_blocks=True)
        env.globals['raise_exception'] = fail
        env.globals['strftime_now'] = lambda fmt: datetime.datetime.now().strftime(fmt)
        self.template = env.from_string(template)
        generation_path = model / 'generation_config.json'
        generation = json.loads(generation_path.read_text()) if generation_path.exists() else {}
        stops = generation.get('eos_token_id', [])
        if type(stops) is int:
            stops = [stops]
        self.stop_ids = set(stops)
        for token in (self.config.get('eos_token'), '<|eot|>'):
            if isinstance(token, dict):
                token = token.get('content')
            if isinstance(token, str):
                token_id = self.tokenizer.token_to_id(token)
                if token_id is not None:
                    self.stop_ids.add(token_id)
        if not self.stop_ids or any(type(i) is not int or self.tokenizer.id_to_token(i) is None
                                    for i in self.stop_ids):
            raise ValueError('invalid or missing EOS token IDs')

    def render(self, messages, reasoning_effort='xhigh', current_date=None):
        if not isinstance(messages, list) or not 1 <= len(messages) <= 256:
            raise ValueError('messages must contain 1..256 messages')
        clean = []
        for message in messages:
            if not isinstance(message, dict) or message.get('role') not in {
                    'system', 'developer', 'user', 'assistant'}:
                raise ValueError('only system/developer/user/assistant text messages are supported')
            if not isinstance(message.get('content'), str):
                raise ValueError('message content must be a string')
            if set(message) - {'role', 'content', 'reasoning_content'}:
                raise ValueError('unsupported message fields')
            if 'reasoning_content' in message and (message['role'] != 'assistant' or
                                                   not isinstance(message['reasoning_content'], str)):
                raise ValueError('reasoning_content must be an assistant string')
            clean.append(dict(message))
        if sum(len(m['content']) + len(m.get('reasoning_content', '')) for m in clean) > MAX_BODY:
            raise ValueError('messages too large')
        kwargs = dict(messages=clean, bos_token=self.config['bos_token'],
                      eos_token=self.config['eos_token'], add_generation_prompt=True,
                      reasoning_effort=reasoning_effort)
        if current_date is not None:
            kwargs['current_date'] = current_date
        return self.template.render(**kwargs)

    def encode(self, messages, reasoning_effort='xhigh'):
        return self.tokenizer.encode(self.render(messages, reasoning_effort),
                                     add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def parse_answer(text):
    """Generation continues an already-rendered '<｜start｜>assistant' prefix.

    Do not expose self/commentary/tool channels as final answer. Truncated headers
    produce no answer; plain body fallback is intentionally not used.
    """
    text = '<｜start｜>assistant' + text
    pattern = re.compile(r'<(?:｜start｜|\|start\|)>assistant\s+to=([^<\s]+)'
                         r'<(?:｜message｜|\|message\|)>(.*?)'
                         r'(?=<(?:｜start｜|\|start\|)>|<\|eo[mt]\|>|<\|end_of_text\|>|$)', re.S)
    result = {'role': 'assistant', 'content': ''}
    reasoning = []
    for match in pattern.finditer(text):
        if match[1] == 'user':
            result['content'] += match[2]
        elif match[1] == 'self':
            reasoning.append(match[2])
    if reasoning:
        result['reasoning_content'] = ''.join(reasoning)
    return result


class EngineError(RuntimeError):
    pass


class NativeEngine:
    def __init__(self, engine, model, ctx, stop_ids, timeout=300):
        self.ctx = integer(ctx, 'ctx', MAX_CONTEXT)
        self.timeout = timeout
        self.stop_ids = set(stop_ids)
        self.lock = threading.Lock()
        self.buffer = b''
        self.proc = subprocess.Popen([str(engine), str(model), str(ctx),
                                     *map(str, sorted(stop_ids))], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=None, bufsize=0)
        assert self.proc.stdin is not None and self.proc.stdout is not None
        os.set_blocking(self.proc.stdin.fileno(), False)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.proc.stdout, selectors.EVENT_READ)
        try:
            if self._line(time.monotonic() + timeout) != 'READY':
                raise EngineError('expected native READY line')
        except BaseException:
            self.close()
            raise

    def _line(self, deadline):
        while b'\n' not in self.buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.selector.select(remaining):
                raise EngineError('native engine timed out')
            block = os.read(self.proc.stdout.fileno(), 4096)
            if not block:
                raise EngineError('native engine closed stdout')
            self.buffer += block
            if len(self.buffer) > 65536:
                raise EngineError('native protocol line too long')
        line, self.buffer = self.buffer.split(b'\n', 1)
        try:
            return line.decode('ascii').rstrip('\r')
        except UnicodeDecodeError as exc:
            raise EngineError('non-ASCII native protocol') from exc

    def generate(self, ids, max_tokens):
        integer(max_tokens, 'max_tokens', MAX_OUTPUT)
        if not ids or len(ids) + max_tokens > self.ctx:
            raise ValueError('prompt tokens + max_tokens exceed context; shorten messages or /reset')
        if any(type(i) is not int or i < 0 for i in ids):
            raise ValueError('invalid prompt token IDs')
        with self.lock:
            deadline = time.monotonic() + self.timeout
            try:
                if self.proc.poll() is not None:
                    raise EngineError('native engine is not running')
                payload = memoryview((' '.join(map(str, [max_tokens, *ids])) + '\n').encode('ascii'))
                with selectors.DefaultSelector() as writer:
                    writer.register(self.proc.stdin, selectors.EVENT_WRITE)
                    while payload:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not writer.select(remaining):
                            raise EngineError('native engine input timed out')
                        try:
                            count = os.write(self.proc.stdin.fileno(), payload)
                        except BlockingIOError:
                            continue
                        payload = payload[count:]
                output = []
                stopped = False
                while True:
                    line = self._line(deadline)
                    if line == 'DONE':
                        return output, ('stop' if stopped or len(output) < max_tokens else 'length')
                    if line.startswith('ERROR '):
                        raise EngineError(line[6:])
                    if not re.fullmatch(r'T [0-9]{1,10}', line):
                        raise EngineError(f'invalid native response: {line[:100]}')
                    token = int(line[2:])
                    if len(output) >= max_tokens or stopped:
                        raise EngineError('native engine exceeded generation limit or EOS')
                    output.append(token)
                    stopped = token in self.stop_ids
            except (OSError, EngineError):
                self.close()  # Never reuse an out-of-sync protocol stream.
                raise

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        for pipe in (self.proc.stdin, self.proc.stdout):
            if pipe:
                pipe.close()
        self.selector.close()


class Chat:
    def __init__(self, tokenizer, engine, max_tokens=64):
        self.tokenizer, self.engine, self.max_tokens = tokenizer, engine, max_tokens

    def complete(self, request):
        if not isinstance(request, dict):
            raise ValueError('request must be a JSON object')
        allowed = {'model', 'messages', 'max_tokens', 'max_completion_tokens', 'stream',
                   'stream_options', 'reasoning_effort'}
        if set(request) - allowed:
            raise ValueError('unsupported request fields: ' + ', '.join(sorted(set(request) - allowed)))
        if type(request.get('stream', False)) is not bool:
            raise ValueError('stream must be boolean')
        if request.get('stream_options', {}) not in ({}, {'include_usage': True}, {'include_usage': False}):
            raise ValueError('unsupported stream_options')
        if 'max_tokens' in request and 'max_completion_tokens' in request:
            raise ValueError('specify only one token limit')
        maximum = request.get('max_completion_tokens', request.get('max_tokens', self.max_tokens))
        integer(maximum, 'max_tokens', MAX_OUTPUT)
        ids = self.tokenizer.encode(request.get('messages'), request.get('reasoning_effort', 'low'))
        output, reason = self.engine.generate(ids, maximum)
        if any(self.tokenizer.tokenizer.id_to_token(i) is None for i in output):
            raise EngineError('native engine emitted an unknown token ID')
        message = parse_answer(self.tokenizer.decode(output))
        return {'id': 'chatcmpl-' + uuid.uuid4().hex, 'object': 'chat.completion',
                'created': int(time.time()), 'model': MODEL_ID,
                'choices': [{'index': 0, 'message': message, 'finish_reason': reason}],
                'usage': {'prompt_tokens': len(ids), 'completion_tokens': len(output),
                          'total_tokens': len(ids) + len(output)}}


def make_server(chat, port):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, fmt, *args):
            print(fmt % args, file=sys.stderr)

        def send_json(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != '/v1/chat/completions':
                self.send_json(404, {'error': {'message': 'not found'}})
                return
            try:
                length = self.headers.get('Content-Length', '')
                if self.headers.get('Transfer-Encoding') or not length.isdecimal() or not 0 < int(length) <= MAX_BODY:
                    raise ValueError('a bounded Content-Length is required')
                raw = self.rfile.read(int(length))
                if len(raw) != int(length):
                    raise ValueError('incomplete request body')
                request = json.loads(raw)
                response = chat.complete(request)
            except (ValueError, UnicodeError) as exc:
                self.send_json(400, {'error': {'message': str(exc), 'type': 'invalid_request_error'}})
                return
            except (EngineError, OSError) as exc:
                self.send_json(502, {'error': {'message': str(exc), 'type': 'engine_error'}})
                return
            if not request.get('stream', False):
                self.send_json(200, response)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.close_connection = True

            def event(delta, finish=None, usage=None):
                chunk = {k: response[k] for k in ('id', 'created', 'model')}
                chunk.update(object='chat.completion.chunk', choices=[
                    {'index': 0, 'delta': delta, 'finish_reason': finish}])
                if usage is not None:
                    chunk.update(choices=[], usage=usage)
                self.wfile.write(('data: ' + json.dumps(chunk, ensure_ascii=False) + '\n\n').encode())
                self.wfile.flush()
            try:
                event({'role': 'assistant'})
                message = response['choices'][0]['message']
                for field in ('reasoning_content', 'content'):
                    if field in message:
                        event({field: message[field]})
                event({}, response['choices'][0]['finish_reason'])
                if request.get('stream_options', {}).get('include_usage'):
                    event({}, usage=response['usage'])
                self.wfile.write(b'data: [DONE]\n\n')
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

    class SerialServer(HTTPServer):
        request_queue_size = 4
        allow_reuse_address = True
    return SerialServer(('127.0.0.1', port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--engine', required=True, type=Path)
    parser.add_argument('--ctx', type=int, default=8192)
    parser.add_argument('--max-tokens', type=int, default=192)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prompt')
    mode.add_argument('--port', type=int)
    args = parser.parse_args(argv)
    try:
        integer(args.ctx, 'ctx', MAX_CONTEXT)
        integer(args.max_tokens, 'max_tokens', MAX_OUTPUT)
        if args.port is not None:
            integer(args.port, 'port', 65535)
        tokenizer = MuseTokenizer(args.model)
        engine = NativeEngine(args.engine.resolve(), args.model.resolve(), args.ctx, tokenizer.stop_ids)
        try:
            chat = Chat(tokenizer, engine, args.max_tokens)
            if args.port is not None:
                with make_server(chat, args.port) as server:
                    print(f'Listening on http://127.0.0.1:{args.port}/v1/chat/completions', file=sys.stderr)
                    server.serve_forever()
            else:
                messages = []
                while True:
                    try:
                        text = args.prompt if args.prompt is not None else input('You> ')
                    except EOFError:
                        break
                    if args.prompt is None and text in {'/quit', '/exit'}:
                        break
                    if args.prompt is None and text == '/reset':
                        messages.clear()
                        continue
                    candidate = messages + [{'role': 'user', 'content': text}]
                    try:
                        result = chat.complete({'messages': candidate, 'reasoning_effort': 'low'})
                    except ValueError as exc:
                        if args.prompt is not None:
                            raise
                        print(str(exc), file=sys.stderr)
                        continue
                    answer = result['choices'][0]['message']
                    print(answer['content'])
                    print(json.dumps({'usage': result['usage'], 'finish_reason': result['choices'][0]['finish_reason']}), file=sys.stderr)
                    messages = candidate + [answer]
                    if args.prompt is not None:
                        break
        finally:
            engine.close()
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, EngineError) as exc:
        print(f'muse_chat: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())