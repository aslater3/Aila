#!/usr/bin/env python3
"""Pinned Muse BF16 downloader and bounded-memory native Q4 exporter.

Only numpy and requests are required. Source shards remain on disk for audit.
Q4 blocks: 32 packed bytes (first half low), LE fp16 scale, LE fp16 min.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time

import numpy as np
import requests

REPO = 'OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored'
REVISION = 'c3dfca9ffb812d77a89ea5976565de8da79242dc'
CHUNK = 32 << 20
BASE = f'https://huggingface.co/{REPO}/resolve/{REVISION}/'


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def digest(path, git=False):
    h = hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as f:
        while data := f.read(8 << 20):
            h.update(data)
    return h.hexdigest()


def fetch_range(name, start, end, total):
    for attempt in range(8):
        try:
            # Distinct URLs prevent proxies from reusing a different range.
            with requests.get(BASE + name + f'?range={start}-{end}',
                              headers={'Range': f'bytes={start}-{end-1}',
                                       'Accept-Encoding': 'identity'},
                              timeout=(20, 90), stream=True) as r:
                expected = f'bytes {start}-{end-1}/{total}'
                if r.status_code != 206 or r.headers.get('Content-Range') != expected:
                    raise ValueError((r.status_code, r.headers.get('Content-Range'), expected))
                data = r.content
                if len(data) != end - start:
                    raise ValueError(f'short range: {len(data)} != {end-start}')
                return data
        except (requests.RequestException, ValueError) as exc:
            print('retry', name, start, attempt, str(exc)[:180], flush=True)
            time.sleep(min(20, 1 + attempt * 2))
    raise RuntimeError(f'failed range {name}:{start}-{end}')


def download(root, workers):
    source = root / 'source'
    source.mkdir(parents=True, exist_ok=True)
    meta_path = root / 'hf-metadata.json'
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        r = requests.get(f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true', timeout=60)
        r.raise_for_status()
        meta = r.json()
        if meta['sha'] != REVISION:
            raise ValueError('revision mismatch')
        atomic_json(meta_path, meta)
    if meta.get('sha') != REVISION or meta.get('id') != REPO:
        raise ValueError('cached Hugging Face metadata identity mismatch')
    wanted = [s for s in meta['siblings'] if s['rfilename'].startswith('model-')
              or s['rfilename'] in ('model.safetensors.index.json', 'config.json',
                  'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
                  'chat_template.jinja', 'processor_config.json')]
    jobs = []
    states = {}
    handles = {}
    for entry in wanted:
        name, size = entry['rfilename'], entry['size']
        path = source / name
        if path.exists():
            continue  # All existing and new files are checksummed below.
        part = source / (name + '.part')
        state_path = source / (name + '.ranges.json')
        state = json.loads(state_path.read_text()) if state_path.exists() and part.exists() else []
        if not isinstance(state, list):
            raise ValueError('invalid range resume state')
        fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o644)
        os.ftruncate(fd, size)
        handles[name] = fd
        states[name] = set(state)
        for start in range(0, size, CHUNK):
            if start not in states[name]:
                jobs.append((name, start, min(size, start + CHUNK), size))
    print('download', len(jobs), 'ranges', sum(b-a for _, a, b, _ in jobs), 'bytes', flush=True)
    def worker(job):
        name, start, end, total = job
        data = fetch_range(name, start, end, total)
        view = memoryview(data)
        offset = start
        while view:
            n = os.pwrite(handles[name], view, offset)
            if n <= 0:
                raise OSError('short pwrite')
            view = view[n:]
            offset += n
        return name, start
    try:
        with cf.ThreadPoolExecutor(workers) as pool:
            for i, future in enumerate(cf.as_completed([pool.submit(worker, j) for j in jobs])):
                name, start = future.result()
                # Data reaches stable storage before its resume marker.
                os.fdatasync(handles[name])
                states[name].add(start)
                atomic_json(source / (name + '.ranges.json'), sorted(states[name]))
                if i % 20 == 0:
                    print('downloaded ranges', i + 1, '/', len(jobs), flush=True)
    finally:
        for fd in handles.values():
            os.close(fd)
    for entry in wanted:
        name, size = entry['rfilename'], entry['size']
        path = source / name
        candidate = path if path.exists() else source / (name + '.part')
        git = 'lfs' not in entry
        expected = entry['blobId'] if git else entry['lfs']['sha256']
        actual = digest(candidate, git)
        if candidate.stat().st_size != size or actual != expected:
            raise ValueError(f'HF checksum mismatch: {name}: {actual} != {expected}')
        if candidate != path:
            candidate.replace(path)
        print('HF verified', name, actual, flush=True)
    atomic_json(root / 'source-verification.json', {'repository': REPO, 'revision': REVISION,
                'files': {e['rfilename']: {'size': e['size'], 'checksum':
                 e.get('lfs', {}).get('sha256', e['blobId']),
                 'algorithm': 'sha256' if 'lfs' in e else 'git-blob-sha1'} for e in wanted}})


def normalize(name):
    if name.startswith('model.language_model.'):
        return name[len('model.language_model.'):]
    if name.startswith('language_model.'):
        return name[len('language_model.'):]
    if name == 'lm_head.weight':
        return name
    if name.startswith('model.') and (name.startswith('model.layers.') or name in
                                     ('model.embed_tokens.weight', 'model.norm.weight')):
        return name[len('model.'):]
    return None


def read_header(path):
    with path.open('rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        if n > 64 << 20:
            raise ValueError('oversized safetensors header')
        return 8 + n, json.loads(f.read(n))


def floats(raw, dtype):
    if dtype == 'BF16':
        return (np.frombuffer(raw, dtype='<u2').astype(np.uint32) << 16).view(np.float32)
    if dtype == 'F32':
        return np.frombuffer(raw, dtype='<f4')
    if dtype == 'F16':
        return np.frombuffer(raw, dtype='<f2').astype(np.float32)
    raise ValueError(f'unsupported dtype {dtype}')


def quantize(values):
    x = values.reshape(-1, 64)
    bias = x.min(axis=1)
    scale = (x.max(axis=1) - bias) / np.float32(15)
    divisor = np.where(scale == 0, np.float32(1), scale)
    q = np.clip(np.rint((x - bias[:, None]) / divisor[:, None]), 0, 15).astype(np.uint8)
    out = np.empty((len(x), 36), dtype=np.uint8)
    out[:, :32] = q[:, :32] | (q[:, 32:] << 4)
    out[:, 32:34] = scale.astype('<f2').view(np.uint8).reshape(-1, 2)
    out[:, 34:36] = bias.astype('<f2').view(np.uint8).reshape(-1, 2)
    if not np.isfinite(scale.astype('<f2')).all() or not np.isfinite(bias.astype('<f2')).all():
        raise ValueError('Q4 fp16 metadata overflow')
    return out


def pack(root):
    source, out = root / 'source', root / 'q4'
    out.mkdir(exist_ok=True)
    index, records, skipped = {}, {}, []
    for shard in sorted(source.glob('model-*.safetensors')):
        base, header = read_header(shard)
        with shard.open('rb') as f:
            for key, tensor in header.items():
                if key == '__metadata__':
                    continue
                name = normalize(key)
                if name is None:
                    skipped.append(key)
                    continue
                if name in index:
                    raise ValueError(f'duplicate normalized name: {name}')
                shape, dtype = tensor['shape'], tensor['dtype']
                count = math.prod(shape)
                width = {'BF16': 2, 'F32': 4, 'F16': 2}[dtype]
                start, end = tensor['data_offsets']
                if end - start != count * width:
                    raise ValueError(f'bad tensor length {key}')
                if len(shape) not in (1, 2, 3) or (len(shape) > 1 and shape[-1] % 64):
                    raise ValueError(f'unsupported shape {key}: {shape}')
                path = out / (name + '.bin')
                tmp = path.with_name(path.name + '.tmp')
                f.seek(base + start)
                sample_error = 0.0
                with tmp.open('wb') as dest:
                    remaining = count
                    while remaining:
                        take = min(remaining, 4 << 20)
                        raw = f.read(take * width)
                        if len(raw) != take * width:
                            raise ValueError('truncated tensor')
                        values = floats(raw, dtype)
                        if not np.isfinite(values).all():
                            raise ValueError(f'nonfinite tensor {key}')
                        if len(shape) == 1:
                            dest.write(values.astype('<f4').tobytes())
                        else:
                            packed = quantize(values)
                            dest.write(packed.tobytes())
                            # Independently decode bounded samples from each chunk.
                            p = packed[:8]
                            q = np.concatenate((p[:, :32] & 15, p[:, :32] >> 4), axis=1).astype(np.float32)
                            s = p[:, 32:34].copy().view('<f2').reshape(-1).astype(np.float32)
                            b = p[:, 34:36].copy().view('<f2').reshape(-1).astype(np.float32)
                            decoded = q * s[:, None] + b[:, None]
                            original = values[:len(p)*64].reshape(-1, 64)
                            error = np.abs(decoded - original)
                            bound = (original.max(axis=1)-original.min(axis=1))/30 + np.abs(b)*0.001 + np.abs(s)*0.015 + 1e-5
                            if not (error <= bound[:, None]).all():
                                raise ValueError(f'dequant sample failure {key}')
                            sample_error = max(sample_error, float(error.max()))
                        remaining -= take
                expected_size = count * 4 if len(shape) == 1 else count // 64 * 36
                if tmp.stat().st_size != expected_size:
                    raise ValueError('output size mismatch')
                tmp.replace(path)
                index[name] = shape
                records[name] = {'source_key': key, 'source_shard': shard.name,
                                 'source_dtype': dtype, 'bytes': expected_size,
                                 'sha256': digest(path), 'sample_max_abs_error': sample_error}
                print('packed', name, shape, expected_size, flush=True)
    weight_map = json.loads((source / 'model.safetensors.index.json').read_text())['weight_map']
    expected = {normalize(k) for k in weight_map if normalize(k) is not None}
    if set(index) != expected or not index:
        raise ValueError(f'incomplete text export: missing {expected-set(index)}')
    for name in ('config.json', 'generation_config.json', 'tokenizer.json',
                 'tokenizer_config.json', 'chat_template.jinja', 'processor_config.json'):
        (out / name).write_bytes((source / name).read_bytes())
    atomic_json(out / 'index.json', index)
    atomic_json(root / 'conversion-verification.json', {'repository': REPO, 'revision': REVISION,
                'group_size': 64, 'block_bytes': 36, 'norm_offset': 0,
                'tensors': records, 'skipped_nontext_keys': skipped})
    print('COMPLETE', len(index), 'text tensors', sum(r['bytes'] for r in records.values()), 'bytes', out, flush=True)


def verify(root):
    """Read final disk artifacts, validate hashes, norms, and boundary Q4 blocks."""
    out, source = root / 'q4', root / 'source'
    manifest = json.loads((root / 'conversion-verification.json').read_text())
    index = json.loads((out / 'index.json').read_text())
    if manifest['revision'] != REVISION or set(index) != set(manifest['tensors']):
        raise ValueError('manifest/index mismatch')
    expected_names = {normalize(k) for k in json.loads(
        (source / 'model.safetensors.index.json').read_text())['weight_map']
                      if normalize(k) is not None}
    if set(index) != expected_names:
        raise ValueError('text tensor inventory mismatch')
    headers = {}
    total, norm_count, block_count = 0, 0, 0
    for name, shape in index.items():
        rec = manifest['tensors'][name]
        path = out / (name + '.bin')
        count = math.prod(shape)
        expected_size = count * 4 if len(shape) == 1 else count // 64 * 36
        if path.stat().st_size != expected_size or rec['bytes'] != expected_size:
            raise ValueError(f'bad output size {name}')
        if digest(path) != rec['sha256']:
            raise ValueError(f'output checksum mismatch {name}')
        shard = source / rec['source_shard']
        if shard not in headers:
            headers[shard] = read_header(shard)
        base, header = headers[shard]
        tensor = header[rec['source_key']]
        if tensor['shape'] != shape:
            raise ValueError(f'source shape mismatch {name}')
        width = {'BF16': 2, 'F32': 4, 'F16': 2}[tensor['dtype']]
        with shard.open('rb') as src, path.open('rb') as packed:
            if len(shape) == 1:
                src.seek(base + tensor['data_offsets'][0])
                expected = floats(src.read(count * width), tensor['dtype']).astype('<f4').tobytes()
                if packed.read() != expected:
                    raise ValueError(f'norm differs from unchanged source {name}')
                norm_count += 1
            else:
                for block in sorted({0, count // 128, count // 64 - 1}):
                    src.seek(base + tensor['data_offsets'][0] + block * 64 * width)
                    x = floats(src.read(64 * width), tensor['dtype'])
                    packed.seek(block * 36)
                    data = packed.read(36)
                    codes = np.frombuffer(data[:32], dtype=np.uint8)
                    q = np.concatenate((codes & 15, codes >> 4)).astype(np.float32)
                    scale, bias = struct.unpack('<ee', data[32:])
                    true_scale = float((x.max() - x.min()) / np.float32(15))
                    true_bias = float(x.min())
                    if data[32:] != struct.pack('<ee', true_scale, true_bias):
                        raise ValueError(f'fp16 metadata mismatch {name}')
                    expected_q = np.clip(np.rint((x - x.min()) /
                                         (np.float32(true_scale) if true_scale else np.float32(1))), 0, 15)
                    if not np.array_equal(q, expected_q):
                        raise ValueError(f'nibble layout/code mismatch {name}')
                    error = float(np.abs(q * scale + bias - x).max())
                    bound = true_scale / 2 + abs(bias - true_bias) + 15 * abs(scale - true_scale) + 1e-5
                    if error > bound:
                        raise ValueError(f'disk dequantization mismatch {name}')
                    block_count += 1
        total += expected_size
    for name in ('config.json', 'generation_config.json', 'tokenizer.json',
                 'tokenizer_config.json', 'chat_template.jinja', 'processor_config.json'):
        if (out / name).read_bytes() != (source / name).read_bytes():
            raise ValueError(f'asset differs from source: {name}')
    report = {'revision': REVISION, 'tensor_count': len(index), 'weight_bytes': total,
              'unchanged_f32_norm_tensors': norm_count, 'disk_q4_blocks_checked': block_count,
              'all_output_sha256_verified': True, 'assets_byte_identical': True}
    atomic_json(root / 'disk-verification.json', report)
    print('DISK VERIFIED', json.dumps(report), flush=True)


def self_test():
    x = np.concatenate((np.arange(64, dtype=np.float32), np.full(64, -2, np.float32)))
    p = quantize(x)
    assert p.shape == (2, 36)
    assert p[0, 0] & 15 == 0 and p[0, 31] >> 4 == 15
    assert p[1, :32].sum() == 0
    assert p[1, 34:36].copy().view('<f2')[0] == -2
    assert floats(struct.pack('<HH', 0x3f80, 0xc000), 'BF16').tolist() == [1.0, -2.0]
    assert normalize('model.language_model.layers.0.self_attn.q_proj.weight') == 'layers.0.self_attn.q_proj.weight'
    print('self-test passed', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path.home() / 'Aila-local/Muse')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--download-only', action='store_true')
    ap.add_argument('--pack-only', action='store_true')
    ap.add_argument('--verify-only', action='store_true', help='verify disk outputs without downloading or packing')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    args.root.mkdir(parents=True, exist_ok=True)
    if args.verify_only:
        verify(args.root)
        return
    if not args.pack_only:
        download(args.root, args.workers)
    if not args.download_only:
        pack(args.root)
        verify(args.root)


if __name__ == '__main__':
    main()
