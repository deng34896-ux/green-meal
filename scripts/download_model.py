"""下载 Qwen2.5-0.5B-Instruct 到 作品主文件夹/models/Qwen2.5-0.5B-Instruct。

用法：
    python scripts/download_model.py            # 默认走 ModelScope（国内网络更稳）
    python scripts/download_model.py --hf       # 走 HuggingFace（需要能访问 huggingface.co）

下载完成后即可直接运行 cli / server，无需再改任何路径。
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
DEFAULT_TARGET = os.path.join(PROJECT_ROOT, 'models', 'Qwen2.5-0.5B-Instruct')
MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'


def main():
    parser = argparse.ArgumentParser(description='下载 Qwen2.5-0.5B-Instruct 模型')
    parser.add_argument('--target', default=DEFAULT_TARGET, help='保存目录')
    parser.add_argument('--hf', action='store_true', help='使用 HuggingFace 而非 ModelScope 下载')
    args = parser.parse_args()

    os.makedirs(args.target, exist_ok=True)
    if args.hf:
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_ID, local_dir=args.target)
    else:
        try:
            from modelscope import snapshot_download
        except ImportError:
            print('[错误] 未安装 modelscope，请先执行: pip install modelscope')
            sys.exit(1)
        snapshot_download(MODEL_ID, local_dir=args.target)

    print('[完成] 模型已保存到: %s' % args.target)
    print('       如移动了目录，请设置环境变量 QWEN_MODEL_PATH 指向新的模型目录。')


if __name__ == '__main__':
    main()
