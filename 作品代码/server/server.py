import socket
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import warnings
import os
import re
import jieba
import logging

# 禁用不必要的警告
warnings.filterwarnings("ignore")
jieba.setLogLevel(logging.ERROR)

# 初始化配置：路径由 作品代码/config.py 统一提供，可用环境变量覆盖
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import QWEN_MODEL_PATH, INGREDIENTS_FILE

model_name = QWEN_MODEL_PATH
seasonal_file = INGREDIENTS_FILE

# 配置参数：默认只监听本机，跨机器访问时设置环境变量 SERVER_HOST=0.0.0.0
HOST = os.environ.get('SERVER_HOST', '127.0.0.1')
PORT = int(os.environ.get('SERVER_PORT', '8080'))
BUFFER_SIZE = 4096
MAX_NEW_TOKENS = int(os.environ.get('MAX_NEW_TOKENS', '900'))

# 用户档案系统
user_profile = {
    "needs": [],
    "restrictions": [],
}

# 特殊需求映射表
NUTRITION_MAPPING = {
    "补铁": "富含铁元素",
    "补钙": "高钙",
    "控糖": "低糖",
    "减肥": "低热量",
    "健身": "高蛋白",
    "素食": "无荤腥",
}

print("正在加载模型，请稍候...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto").to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name)
print(f"模型加载完成！（设备：{device}）\n")

# 初始化对话系统
system_prompt = """你是资深营养师，具备以下能力：
1. 优先使用新鲜食材
2. 规避用户饮食禁忌
3. 给出专业但易懂的建议"""
messages = [{"role": "system", "content": system_prompt}]


def load_seasonal_veggies(file_path: str) -> list:
    """加载食材数据库"""
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"食材库文件 {file_path} 不存在")

        all_veggies = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                veggie = line.strip()
                if veggie:
                    all_veggies.append(veggie)

        if not all_veggies:
            raise ValueError("文件格式错误：未找到有效的食材数据")

        print("\033[92m已识别食材库文件\033[0m")
        return list(set(all_veggies))

    except Exception as e:
        print(f"\033[91m警告：{str(e)}，请检查食材库文件\033[0m")
        return []


def get_all_veggies():
    """获取所有食材"""
    return load_seasonal_veggies(seasonal_file)


def build_recipe_prompt(available_veggies) -> str:
    """构建智能食谱提示"""
    all_veggies = "、".join(available_veggies)
    needs_desc = "、".join(user_profile["needs"]) or "均衡营养"

    return f"""作为五星级营养师，请推荐几种使用以下食材可以做的健康食谱：
可用食材：{all_veggies}
营养重点：{needs_desc}
饮食限制：{'、'.join(user_profile['restrictions']) or '无'}

请按专业格式回复：


【菜品】
【食材组合】主材2种+辅材1-2种
【烹饪步骤】家庭友好型做法（3-5步)
【营养数据】热量和营养素占比
【小贴士】1条实用建议"""


def format_recipe(response: str) -> list:
    """增强型食谱格式化"""
    recipe_sections = response.split("【菜品")
    recipes = []
    for recipe in recipe_sections[1:]:
        recipe = "【菜品" + recipe
        sections = {
            "食材组合": "",
            "烹饪步骤": "",
            "营养数据": "",
            "小贴士": ""
        }
        current_section = None
        for line in recipe.split("\n"):
            if "【" in line and "】" in line:
                section = line.split("】")[0][1:]
                if section in sections:
                    current_section = section
                    sections[section] += line.split("】")[1].strip() + "\n"
            elif current_section:
                sections[current_section] += line.strip() + "\n"
        recipes.append(sections)
    return recipes


def generate_recommendation(available_veggies) -> str:
    """让本地 Qwen 模型生成推荐，并整理为可直接发送的文本"""
    recipe_prompt = build_recipe_prompt(available_veggies)
    messages.append({"role": "user", "content": recipe_prompt})

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
        do_sample=True
    )

    response = tokenizer.decode(
        generated_ids[0][model_inputs.input_ids.shape[-1]:],
        skip_special_tokens=True
    )
    messages.append({"role": "assistant", "content": response})

    formatted_recipes = format_recipe(response)
    if not formatted_recipes:
        # 模型没按【菜品】格式输出时，直接返回原文，避免客户端收到空结果
        return "\n✨ 推荐的菜品做法 ✨\n" + response.strip() + "\n" + "-" * 60 + "\n"

    server_response = "\n✨ 推荐的菜品做法 ✨\n"
    for i, recipe in enumerate(formatted_recipes, start=1):
        server_response += f"【菜品{i}】\n"
        server_response += f"食材组合：\n{recipe['食材组合'].strip()}\n"
        server_response += f"烹饪步骤：\n{recipe['烹饪步骤'].strip()}\n"
        server_response += f"营养数据：\n{recipe['营养数据'].strip()}\n"
        server_response += f"小贴士：\n{recipe['小贴士'].strip()}\n"
        server_response += "-" * 60 + "\n"
    return server_response


def split_items(text: str) -> list:
    """把“番茄,土豆、胡萝卜”拆成列表，去掉空项"""
    items = [x.strip() for x in re.split(r"[,，、\s]+", text) if x.strip()]
    return items


def run_server():
    # 1. 创建TCP socket
    try:
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        print("Socket created successfully")
    except socket.error as err:
        print(f"Socket creation failed with error: {err}")
        sys.exit(1)

    # 2. 设置socket选项，允许地址和端口重用
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    # 3. 绑定socket到指定地址和端口
    try:
        server_socket.bind((HOST, PORT))
        print(f"Socket bound to {HOST}:{PORT}")
    except socket.error as err:
        print(f"Socket bind failed with error: {err}")
        server_socket.close()
        sys.exit(1)

    # 4. 开始监听连接
    server_socket.listen(1)
    print(f"Server listening on port {PORT}...")

    # 5. 接受客户端连接
    conn, addr = server_socket.accept()
    print(f"Connection accepted from {addr[0]}:{addr[1]}")

    # 6. 通信循环
    try:
        # 会话内食材库（修改只保留在内存中，不改动项目自带的数据文件）
        available_veggies = get_all_veggies()

        # 连接建立后先推一份推荐
        conn.sendall(generate_recommendation(available_veggies).encode('utf-8'))
        print(f"Server: 已发送初始推荐（{len(available_veggies)} 种食材）")

        while True:
            # 接收客户端数据
            data = conn.recv(BUFFER_SIZE)
            if not data:
                print("Client disconnected")
                break

            client_msg = data.decode('utf-8', errors='replace').strip()
            if not client_msg:
                continue
            print(f"Client: {client_msg}")

            if client_msg.lower() in ('exit', 'quit'):
                conn.sendall("Server: 再见，祝饮食健康！".encode('utf-8'))
                print("Client requested to exit. Closing connection.")
                break

            if client_msg.startswith("UPDATE:"):
                # 格式示例: "UPDATE:番茄,土豆,胡萝卜"
                new_items = split_items(client_msg[7:])
                merged = list(dict.fromkeys(available_veggies + new_items))
                available_veggies = merged
                reply = f"Server: 食材库已更新，当前共 {len(available_veggies)} 种食材：{'、'.join(available_veggies)}"
                conn.sendall(reply.encode('utf-8'))
                continue

            # 指令：偏好/限制/喜欢，其余文本按补充食材处理
            handled = False
            for prefix, key in (("偏好", "needs"), ("限制", "restrictions"), ("喜欢", "needs")):
                if client_msg.startswith(prefix):
                    items = split_items(client_msg[len(prefix):].rstrip(":： "))
                    user_profile[key] = list(dict.fromkeys(user_profile[key] + items))
                    conn.sendall(f"Server: 已记录{prefix} -> {'、'.join(user_profile[key])}".encode('utf-8'))
                    handled = True
                    break
            if handled:
                continue

            extra = split_items(client_msg)
            if extra:
                available_veggies = list(dict.fromkeys(available_veggies + extra))
            conn.sendall(generate_recommendation(available_veggies).encode('utf-8'))

    except KeyboardInterrupt:
        print("\nServer interrupted by user")
    except socket.error as err:
        print(f"Socket error occurred: {err}")
    finally:
        # 7. 关闭连接
        conn.close()
        server_socket.close()
        print("Server shutdown complete")


if __name__ == "__main__":
    run_server()
