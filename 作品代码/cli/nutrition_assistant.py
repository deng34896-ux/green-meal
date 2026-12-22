import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import warnings
import os
import re
import jieba
import logging

# 禁用不必要的警告
warnings.filterwarnings("ignore")
# 设置 jieba 的日志级别为 ERROR，避免输出初始化信息
jieba.setLogLevel(logging.ERROR)

# 初始化配置：路径由 作品代码/config.py 统一提供，可用环境变量 QWEN_MODEL_PATH 覆盖
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import QWEN_MODEL_PATH, INGREDIENTS_FILE

model_name = QWEN_MODEL_PATH
seasonal_file = INGREDIENTS_FILE

print("正在加载模型，请稍候...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name)
print(f"模型加载完成！（设备：{device}）\n")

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
    "素食": "无荤腥"
}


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


def parse_user_input(text: str) -> dict:
    """智能解析用户输入"""
    result = {
        "needs": [],
        "meal_type": "",
        "restrictions": [],
    }

    for keyword, desc in NUTRITION_MAPPING.items():
        if keyword in text:
            result["needs"].append(desc)

    meal_types = r"(早餐|早午餐|午餐|晚餐|便当|加餐|宵夜|点心|下午茶)"
    if match := re.search(meal_types, text):
        result["meal_type"] = match.group()

    if "素食" in text:
        result["restrictions"].append("无荤腥")
    if "不要" in text or "忌口" in text:
        result["restrictions"].extend(re.findall(r"(不要|忌口)(\w+)", text))

    return result


def update_profile_from_input(text: str):
    """根据自然语言更新用户档案"""
    parsed = parse_user_input(text)

    user_profile["needs"] = list(set(
        user_profile["needs"] + parsed["needs"]
    ))

    user_profile["restrictions"] = list(set(
        user_profile["restrictions"] + parsed["restrictions"]
    ))


def build_recipe_prompt(available_veggies) -> str:
    """构建智能食谱提示"""
    all_veggies = "、".join(available_veggies)
    needs_desc = "、".join(user_profile["needs"]) or "均衡营养"

    return f"""作为五星级营养师，请推荐几种使用以下食材可以做的健康食谱：
可用食材：{all_veggies}
营养重点：{needs_desc}
饮食限制：{'、'.join(user_profile['restrictions']) or '无'}

请按专业格式回复：
【菜品1】
【食材组合】主材2种+辅材1-2种
【烹饪步骤】家庭友好型做法（3-5步）
【营养数据】热量和营养素占比
【小贴士】1条实用建议

【菜品2】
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


def extract_ingredients(ingredient_text: str) -> list:
    """从食材组合文本中提取食材列表"""
    # 标准化食材文本
    normalized = re.sub(r'[、，,]', ' ', ingredient_text)
    normalized = re.sub(r'\d+[克gkg斤两片块根个只]*', '', normalized)
    # 提取2-4个中文字符的食材
    ingredients = re.findall(r'[\u4e00-\u9fa5]{2,4}', normalized)
    # 过滤非食材词汇
    non_food_words = ["主材", "辅材", "适量", "少许", "加入", "继续", "最后"]
    return [ing for ing in ingredients if ing not in non_food_words]


def check_missing_ingredients(recipe_ingredients: list, available_ingredients: list) -> list:
    """检查缺失的食材（对比菜谱食材和食材库）"""
    return [ing for ing in recipe_ingredients if ing not in available_ingredients]


# 初始化对话系统
system_prompt = """你是资深营养师，具备以下能力：
1. 优先使用新鲜食材
2. 规避用户饮食禁忌
3. 给出专业但易懂的建议"""
messages = [{"role": "system", "content": system_prompt}]

# 主交互循环
while True:
    try:
        # 加载当前食材库
        available_veggies = get_all_veggies()

        # 构建并发送提示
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
            max_new_tokens=1500,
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

        # 格式化菜谱
        formatted_recipes = format_recipe(response)
        print("\n\033[1;92m✨ 推荐的菜品做法 ✨\033[0m")
        for i, recipe in enumerate(formatted_recipes, start=1):
            print(f"【菜品{i}】")
            print(f"\033[96m食材组合：\033[0m\n{recipe['食材组合'].strip()}")
            print("-" * 60)

        while True:
            choice = input("\033[94m请选择你想做的菜品编号（输入 # 退出系统，输入数字选择菜品）：\033[0m")
            if choice == '#':
                print("\n感谢使用膳食营养搭配系统！")
                exit()

            try:
                choice = int(choice) - 1
                if 0 <= choice < len(formatted_recipes):
                    selected_recipe = formatted_recipes[choice]

                    # 提取菜谱中的食材
                    recipe_ingredients = extract_ingredients(selected_recipe['食材组合'])

                    # 检查缺失食材（对比菜谱食材和食材库）
                    missing = check_missing_ingredients(recipe_ingredients, available_veggies)

                    # 显示结果
                    print("\n\033[1;93m食材检查结果：\033[0m")
                    print(f"\033[92m✓ 食材库现有食材：{', '.join(available_veggies)}\033[0m")

                    if missing:
                        print(f"\033[91m⚠️ 食材库缺少以下食材：{', '.join(missing)}\033[0m")
                        print("\033[93m请先补充这些食材到食材库！\033[0m")
                    else:
                        print("\033[92m✓ 食材库已包含所有所需食材！\033[0m")

                    # 显示完整菜谱
                    print(f"\n\033[1;92m✨ 菜品详情 ✨\033[0m")
                    print(f"【食材组合】\n{selected_recipe['食材组合'].strip()}")
                    print(f"【烹饪步骤】\n{selected_recipe['烹饪步骤'].strip()}")
                    print(f"【小贴士】\n{selected_recipe['小贴士'].strip()}")
                    print("-" * 60)
                    break
                else:
                    print("\033[91m输入的编号无效，请重新输入。\033[0m")
            except ValueError:
                print("\033[91m输入无效，请输入有效的菜品编号或 # 退出。\033[0m")

        if len(messages) > 5:
            messages = [messages[0]] + messages[-4:]

    except KeyboardInterrupt:
        print("\n\033[93m对话已中断\033[0m")
        break
    except Exception as e:
        print(f"\n\033[91m错误：{str(e)}\033[0m")
        continue