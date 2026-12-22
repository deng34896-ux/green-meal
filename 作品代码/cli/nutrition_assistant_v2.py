import os
import sys
from transformers import AutoModelForCausalLM, AutoTokenizer
import warnings
import jieba
import logging
from enum import Enum, auto
from typing import Set, List, Dict
from colorama import Fore, Style, init

# 初始化colorama
init(autoreset=True)


# 健康状态枚举
class HealthStatus(Enum):
    UNDERWEIGHT = auto()
    NORMAL = auto()
    OVERWEIGHT = auto()
    OBESE = auto()


# 配置常量
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import QWEN_MODEL_PATH, INGREDIENTS_FILE


class Config:
    MODEL_PATH = QWEN_MODEL_PATH
    INGREDIENTS_FILE = INGREDIENTS_FILE
    GENERATION_CONFIG = {
        "max_new_tokens": 1000,
        "temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
        "do_sample": True
    }


# 初始化设置
warnings.filterwarnings("ignore")
jieba.setLogLevel(logging.ERROR)


class NutritionAssistant:
    def __init__(self):
        """初始化膳食营养搭配系统"""
        self.model = None
        self.tokenizer = None
        self.user_profile = {
            "health_data": {"bmi": None, "status": None},
            "dietary_needs": [],
            "restrictions": [],
            "region": "中式"
        }
        self.messages = []
        self.available_veggies: Set[str] = set()
        self._initialize_system()

        # 健康策略配置
        self.HEALTH_STRATEGIES = {
            HealthStatus.UNDERWEIGHT: {
                "focus": ["高热量", "高蛋白"],
                "avoid": ["低热量"],
                "cooking_methods": ["炖", "烩"],
                "ingredient_hints": ["牛肉", "鸡蛋"]
            },
            HealthStatus.NORMAL: {
                "focus": ["均衡营养"],
                "avoid": [],
                "cooking_methods": ["炒", "蒸"],
                "ingredient_hints": ["鸡肉", "蔬菜"]
            },
            HealthStatus.OVERWEIGHT: {
                "focus": ["低GI", "高纤维"],
                "avoid": ["高糖"],
                "cooking_methods": ["蒸", "凉拌"],
                "ingredient_hints": ["鸡胸肉", "西兰花"]
            },
            HealthStatus.OBESE: {
                "focus": ["低卡路里", "高蛋白"],
                "avoid": ["精制碳水"],
                "cooking_methods": ["蒸", "煮"],
                "ingredient_hints": ["鸡胸肉", "豆腐"]
            }
        }

    def _initialize_system(self):
        """初始化模型和对话系统"""
        print(Fore.CYAN + "\n=== 初始化膳食搭配系统 ===")

        # 加载模型
        print(Fore.YELLOW + "正在加载模型...")
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(
            Config.MODEL_PATH,
            torch_dtype="auto",
        ).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_PATH)

        # 加载食材库
        self._load_ingredients()

        # 设置系统提示
        system_prompt = self._build_system_prompt()
        self.messages = [{"role": "system", "content": system_prompt}]
        print(Fore.GREEN + "系统初始化完成！")

    def _load_ingredients(self):
        """加载用户食材库"""
        try:
            with open(Config.INGREDIENTS_FILE, 'r', encoding='utf-8') as f:
                self.available_veggies = {line.strip() for line in f if line.strip()}

            if not self.available_veggies:
                raise ValueError("食材库文件为空")

        except Exception as e:
            print(Fore.RED + f"食材库加载失败: {str(e)}")

    def _build_system_prompt(self) -> str:
        """构建系统提示词"""
        prompt = """你是一位五星级专业营养师，需要根据用户情况推荐健康食谱。要求：
【主菜要求】
1. 必须使用以下食材（至少包含一种）：
   - 蔬菜类：{veggies}
   - 蛋白质类：根据用户健康状态选择
2. 禁止推荐任何主食类菜品：
   - 包括：{forbidden}
3. 必须包含具体蔬菜名称，禁止使用"蔬菜"等泛称
【水果沙拉规则】
1. 仅当用户BMI<28时可选
2. 组合要求：
   - 2-3种水果
   - 可选健康配料：酸奶/坚果/种子类
3. 避免搭配：
   - 超重/肥胖用户避免高糖水果组合
2.适应用户健康状态：
    - 根据用户BMI状态调整推荐的食材和烹饪方式
3. 提供完整的营养数据：
   - 每个菜品需包含以下营养成分（单位：克/千卡）：
     - 热量（千卡）
     - 蛋白质（克）
     - 脂肪（克）
     - 碳水化合物（克）
     - 膳食纤维（克，可选）
   - 示例格式：热量：300千卡；蛋白质：15克；脂肪：8克；碳水化合物：40克
3. 标注烹饪方法：
   - 烹饪步骤需分步骤说明（如3-5步），语言简洁易懂"""

        if self.available_veggies:
            prompt += f"\n可选食材：{'、'.join(list(self.available_veggies)[:10])}等"
        else:
            prompt += "\n注意：用户未提供食材库，请推荐常见食材"
        return prompt

    def collect_health_data(self):
        """收集用户健康信息"""
        print(Fore.CYAN + "\n=== 请输入健康信息 ===")

        # 获取BMI
        while True:
            try:
                bmi = float(input(Fore.BLUE + "请输入您的BMI值: ").strip())
                status = self.determine_bmi_status(bmi)
                self.user_profile["health_data"]["bmi"] = bmi
                self.user_profile["health_data"]["status"] = status
                break
            except ValueError:
                print(Fore.RED + "请输入有效的数字")

        # 设置饮食策略
        strategy = self.HEALTH_STRATEGIES[status]
        self.user_profile.update({
            "dietary_needs": strategy["focus"],
            "restrictions": strategy["avoid"]
        })

        # 显示健康摘要
        print(Fore.GREEN + "\n=== 健康摘要 ===")
        print(f"BMI: {bmi} ({status.name})")
        print(f"营养重点: {'、'.join(strategy['focus'])}")
        if strategy['avoid']:
            print(f"饮食限制: {'、'.join(strategy['avoid'])}")

    def determine_bmi_status(self, bmi: float) -> HealthStatus:
        """根据BMI确定健康状态"""
        if bmi < 18.5:
            return HealthStatus.UNDERWEIGHT
        elif 18.5 <= bmi < 24:
            return HealthStatus.NORMAL
        elif 24 <= bmi < 28:
            return HealthStatus.OVERWEIGHT
        else:
            return HealthStatus.OBESE

    def generate_recipe(self) -> str:
        """生成健康食谱"""
        print(Fore.YELLOW + "\n正在生成膳食营养搭配...")

        # 构建用户提示
        prompt = self._build_user_prompt()
        self.messages.append({"role": "user", "content": prompt})

        # 生成回复
        try:
            text = self.tokenizer.apply_chat_template(
                self.messages,
                tokenize=False,
                add_generation_prompt=True
            )
            inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
            outputs = self.model.generate(**inputs, **Config.GENERATION_CONFIG)
            recipe = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)

            # 清理和验证食谱
            recipe = self._clean_recipe_text(recipe)
            return self._validate_recipe(recipe)
        except Exception as e:
            print(Fore.RED + f"生成失败: {str(e)}")
            return self._get_fallback_recipe()

    def _build_user_prompt(self) -> str:
        """构建用户提示词"""
        status = self.user_profile["health_data"]["status"]
        prompt = f"""请根据以下信息推荐1-3道完整菜品（每道菜必须包含5个模块）：
- 健康状态: {status.name} (BMI: {self.user_profile['health_data']['bmi']})
- 营养重点: {'、'.join(self.user_profile['dietary_needs'])}
- 饮食限制: {'无' if not self.user_profile['restrictions'] else '、'.join(self.user_profile['restrictions'])}
- 烹饪偏好: {self.user_profile['region']}风味

请使用以下格式（不要使用任何Markdown符号如*或**）：
【菜品名称】XXX
【食材组合】XXX
【营养数据】XXX
【烹饪步骤】1. XXX 2. XXX 3. XXX"""

        if self.available_veggies:
            prompt += f"\n- 可用食材: {'、'.join(list(self.available_veggies)[:10])}等"
            prompt += "\n- 可以添加其他常见食材"
        else:
            prompt += "\n- 可用食材: 请推荐常见易购食材"

        return prompt

    def _clean_recipe_text(self, text: str) -> str:
        """清理食谱文本"""
        # 去除常见Markdown符号
        for mark in ["*", "**", "__", "####"]:
            text = text.replace(mark, "")
        # 规范化换行
        text = "\n".join([line.strip() for line in text.split("\n") if line.strip()])
        return text

    def _validate_recipe(self, recipe: str) -> str:
        """验证并调整食谱"""
        # 检查必要模块 - 改为仅在完全缺失时添加
        required_sections = ["菜品名称", "食材组合", "营养数据", "烹饪步骤"]
        missing_sections = []

        for section in required_sections:
            if f"【{section}】" not in recipe and f"{section}：" not in recipe:
                missing_sections.append(section)

        if missing_sections:
            recipe += "\n\n以下部分需要补充：\n" + "\n".join([f"【{sec}】待补充" for sec in missing_sections])

        return recipe


    def display_recipe(self, recipe: str):
        """美化显示食谱"""
        print(Fore.GREEN + "\n=== 推荐食谱 ===")

        # 分部分高亮显示
        sections = {
            "菜品名称": Fore.YELLOW,
            "食材组合": Fore.CYAN,
            "营养数据": Fore.BLUE,
            "烹饪步骤": Fore.MAGENTA,

        }

        current_section = None
        for line in recipe.split('\n'):
            line = line.strip()
            if not line:
                continue

            # 检查是否是新的部分
            section_found = False
            for sec, color in sections.items():
                if line.startswith(f"【{sec}】"):
                    print(f"\n{color}{line}{Style.RESET_ALL}")
                    current_section = sec
                    section_found = True
                    break

            if not section_found:
                if current_section and current_section in sections:
                    print(f"{sections[current_section]}{line}{Style.RESET_ALL}")
                else:
                    print(line)

    def run(self):
        """主运行流程"""
        try:
            self.collect_health_data()

            recipe = self.generate_recipe()
            self.display_recipe(recipe)

            # 显示健康建议
            status = self.user_profile["health_data"]["status"]
            tips = {
                HealthStatus.UNDERWEIGHT: "💡 建议每日加餐2-3次，选择高热量高蛋白食物",
                HealthStatus.OVERWEIGHT: "💡 建议控制晚餐进食时间，减少精制碳水摄入",
                HealthStatus.OBESE: "💡 建议每周150分钟有氧运动，控制每日热量摄入"
            }.get(status, "💡 保持多样化饮食，注意营养均衡")
            print(Fore.CYAN + f"\n{tips}\n")

        except Exception as e:
            print(Fore.RED + f"系统错误: {str(e)}")
        finally:
            user_input = input(Fore.YELLOW + "输入0退出系统...")
            if user_input.strip() == "0":
                print(Fore.GREEN + "感谢使用膳食营养搭配系统")
                exit()


if __name__ == "__main__":
    assistant = NutritionAssistant()
    assistant.run()