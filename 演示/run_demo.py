#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
绿膳精灵（视膳智联）— 本机可演示部分的一键演示脚本。

用法（在 作品主文件夹 下执行）：
    python 演示/run_demo.py vision   # 食材图片识别（ONNX Runtime，CPU）
    python 演示/run_demo.py recipe   # AI 营养师 CLI（BMI 版，需本地 Qwen 模型）
    python 演示/run_demo.py chat     # TCP 服务端 + 客户端对话（需本地 Qwen 模型）
    python 演示/run_demo.py all      # 依次执行以上三项

所有演示结果输出到 演示/输出/ 。
"""
import argparse
import os
import re
import socket
import subprocess
import sys
import time

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DEMO_DIR)
CODE = os.path.join(ROOT, '作品代码')
MATERIAL = os.path.join(DEMO_DIR, '素材')
OUTPUT = os.path.join(DEMO_DIR, '输出')
ANSI_RE = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')

PYTHON = sys.executable


def clean_text(s):
    """去掉 ANSI 颜色与 tqdm 进度条，整理成可读文本。"""
    s = ANSI_RE.sub('', s).replace('\r\n', '\n').replace('\r', '\n')
    lines = []
    for line in s.split('\n'):
        line = line.strip()
        if not line:
            continue
        if 'Loading weights' in line or 'it/s]' in line or re.match(r'^\d+%\s*\|', line):
            continue
        lines.append(line)
    return '\n'.join(lines)


def banner(title):
    print('\n' + '=' * 64)
    print(title)
    print('=' * 64)


# ---------------------------------------------------------------------------
# 1) 图片识别
# ---------------------------------------------------------------------------
def demo_vision():
    banner('[1/3] 食材图片识别（作品代码/edge/edge_image.py，ONNX Runtime CPU）')
    script = os.path.join(CODE, 'edge', 'edge_image.py')
    out_dir = os.path.join(OUTPUT, '识别标注图')
    os.makedirs(out_dir, exist_ok=True)

    images = sorted(f for f in os.listdir(MATERIAL) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    if not images:
        print('演示/素材 下没有图片')
        return False

    report = []
    ok = True
    for name in images:
        src = os.path.join(MATERIAL, name)
        dst = os.path.join(out_dir, os.path.splitext(name)[0] + '_标注.jpg')
        t = time.time()
        proc = subprocess.run(
            [PYTHON, script, '-i', src, '--conf', '0.25', '-o', dst],
            cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace'
        )
        dt = time.time() - t
        text = clean_text(proc.stdout + '\n' + proc.stderr).replace(ROOT, '作品主文件夹').strip()
        print(f'\n--- {name}（用时 {dt:.2f}s）')
        print(text)
        report.append(f'### {name}（用时 {dt:.2f}s）\n{text}\n')
        if proc.returncode != 0:
            ok = False
            print(f'[失败] 退出码 {proc.returncode}')

    with open(os.path.join(OUTPUT, '识别结果.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('绿膳精灵 — 食材图片识别演示结果\n')
        f.write('生成时间：%s\n\n' % time.strftime('%Y-%m-%d %H:%M:%S'))
        f.write('\n'.join(report))
    print(f'\n[完成] 结果文本: {os.path.join(OUTPUT, "识别结果.txt")}')
    print(f'[完成] 标注图片目录: {out_dir}')
    return ok


# ---------------------------------------------------------------------------
# 2) AI 营养师 CLI
# ---------------------------------------------------------------------------
def demo_recipe():
    banner('[2/3] AI 营养师 CLI（作品代码/cli/nutrition_assistant_v2.py，Qwen2.5-0.5B）')
    model_dir = os.path.join(ROOT, 'models', 'Qwen2.5-0.5B-Instruct')
    if not os.path.isdir(model_dir):
        print('[跳过] 未找到本地模型 %s' % model_dir)
        print('       请先运行：python scripts/download_model.py')
        return False

    script = os.path.join(CODE, 'cli', 'nutrition_assistant_v2.py')
    print('输入模拟：BMI=22，随后退出（0）\n')
    t = time.time()
    proc = subprocess.run(
        [PYTHON, script], cwd=ROOT, input='22\n0\n', capture_output=True,
        text=True, encoding='utf-8', errors='replace', timeout=900
    )
    dt = time.time() - t
    text = clean_text(proc.stdout + '\n' + proc.stderr)
    print(text[-3000:])
    with open(os.path.join(OUTPUT, '营养师推荐.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('绿膳精灵 — AI 营养师 CLI 演示记录\n')
        f.write('生成时间：%s，用时 %.1fs\n\n' % (time.strftime('%Y-%m-%d %H:%M:%S'), dt))
        f.write(text + '\n')
    print(f'\n[完成] 用时 {dt:.1f}s，记录已保存: {os.path.join(OUTPUT, "营养师推荐.txt")}')
    return proc.returncode == 0


# ---------------------------------------------------------------------------
# 3) TCP 服务端 / 客户端
# ---------------------------------------------------------------------------
def _recv_until_idle(sock, first_timeout=180.0, idle_timeout=2.0):
    """首包最多等 first_timeout 秒（模型生成慢），收到后空闲 idle_timeout 秒即视为收完。"""
    buf = b''
    sock.settimeout(first_timeout)
    try:
        chunk = sock.recv(8192)
    except socket.timeout:
        return ''
    if not chunk:
        return ''
    buf += chunk
    sock.settimeout(idle_timeout)
    while True:
        try:
            chunk = sock.recv(8192)
        except socket.timeout:
            break
        if not chunk:
            break
        buf += chunk
    return buf.decode('utf-8', 'replace')


def demo_chat():
    banner('[3/3] TCP 服务端 + 客户端对话（作品代码/server/server.py + client/）')
    model_dir = os.path.join(ROOT, 'models', 'Qwen2.5-0.5B-Instruct')
    if not os.path.isdir(model_dir):
        print('[跳过] 未找到本地模型 %s' % model_dir)
        print('       请先运行：python scripts/download_model.py')
        return False

    port = 8099
    env = dict(os.environ, SERVER_PORT=str(port), MAX_NEW_TOKENS='300', PYTHONUNBUFFERED='1')
    log_path = os.path.join(OUTPUT, '服务端运行日志.txt')
    server_log = open(log_path, 'w', encoding='utf-8', newline='\n')
    server = subprocess.Popen(
        [PYTHON, os.path.join(CODE, 'server', 'server.py')],
        cwd=ROOT, env=env, stdout=server_log, stderr=subprocess.STDOUT
    )

    transcript = []
    try:
        # 等待服务端加载模型并监听端口
        deadline = time.time() + 180
        while time.time() < deadline:
            if server.poll() is not None:
                print('[失败] 服务端提前退出，查看日志: %s' % log_path)
                return False
            try:
                sock = socket.create_connection(('127.0.0.1', port), timeout=2)
                break
            except OSError:
                time.sleep(2)
        else:
            print('[失败] 等待服务端监听超时')
            return False

        with sock:
            sock.settimeout(180)
            reply = _recv_until_idle(sock)
            transcript.append('=== 连接建立，服务端主动推送推荐 ===\n' + reply)
            print('\n--- 初始推荐 (%d 字) ---' % len(reply))
            print(reply[:220] + ('...' if len(reply) > 220 else ''))

            steps = [
                ('偏好 低糖、高纤维', '设置偏好'),
                ('UPDATE:番茄,西兰花,鸡胸肉', '更新食材库'),
                ('exit', '退出'),
            ]
            for msg, desc in steps:
                print('\n>>> 客户端发送 (%s): %s' % (desc, msg))
                sock.sendall(msg.encode('utf-8'))
                reply = _recv_until_idle(sock)
                print('<<< 服务端回复: ' + reply.strip())
                transcript.append('=== 客户端: %s ===\n服务端: %s' % (msg, reply.strip()))
    finally:
        server_log.close()
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except Exception:
                server.kill()
        print('\n[信息] 服务端已关闭，运行日志: %s' % log_path)

    with open(os.path.join(OUTPUT, '服务端对话.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('绿膳精灵 — TCP 服务端/客户端对话演示记录\n')
        f.write('生成时间：%s\n\n' % time.strftime('%Y-%m-%d %H:%M:%S'))
        f.write('\n\n'.join(transcript) + '\n')
    print('[完成] 对话记录已保存: %s' % os.path.join(OUTPUT, '服务端对话.txt'))
    return True


def main():
    parser = argparse.ArgumentParser(description='绿膳精灵 — 本机可演示部分一键演示')
    parser.add_argument('task', nargs='?', default='all', choices=['vision', 'recipe', 'chat', 'all'],
                        help='要演示的模块（默认 all）')
    args = parser.parse_args()
    os.makedirs(OUTPUT, exist_ok=True)

    results = {}
    t0 = time.time()
    if args.task in ('vision', 'all'):
        results['图片识别'] = demo_vision()
    if args.task in ('recipe', 'all'):
        results['营养师 CLI'] = demo_recipe()
    if args.task in ('chat', 'all'):
        results['TCP 服务端/客户端'] = demo_chat()

    banner('演示汇总（总用时 %.1fs）' % (time.time() - t0))
    for k, v in results.items():
        print('%-18s %s' % (k, '✅ 通过' if v else '❌ 未通过/跳过'))
    print('输出目录：%s' % OUTPUT)
    sys.exit(0 if all(results.values()) else 1)


if __name__ == '__main__':
    main()
