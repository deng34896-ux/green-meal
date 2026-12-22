import re
import sys
import torch
import time
import cv2
import color
import serial  # 引入串口模块
import socket
import sqlite3
import json
import subprocess
import serial.tools.list_ports
from datetime import datetime
from PyQt5 import QtWidgets, uic, QtGui, QtCore
from PyQt5.QtCore import QTimer, QDateTime, Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QTableWidget, QTableWidgetItem, QHeaderView
from rknn.api import RKNN
from lib.yolov5_rknn_detect import *
from lib.yolov8detect import *
from lib.serialServer import NewQuerySerial
from threading import Thread
from lib.serialServer import TempQuerySerial

HOST = '192.168.67.6'  # 服务器地址
PORT = 8080  # 服务器端口
BUFFER_SIZE = 1024  # 缓冲区大小


class StatusManager:
    def __init__(self):
        self.last_message = ""

    def update_display(self, message):
        if message != self.last_message:
            self.last_message = message


class SerialManager(QThread):
    final_weight = pyqtSignal(float)  # 只保留最终体重信号

    def __init__(self, parent=None):
        super().__init__(parent)
        self.running = False
        self.ser = None
        self.previous_values = []

    def find_microcontroller_port(self):
        for port in serial.tools.list_ports.comports():
            if "1A86" in port.hwid.upper():
                return port.device
        return None

    def run(self):
        self.running = True
        SERIAL_PORT = self.find_microcontroller_port() or "COM3"
        BAUDRATE = 1200

        try:
            self.ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=1)
            while self.running:
                self.ser.write(b'S')
                start_time = time.time()
                all_received_data = b''

                while self.running:
                    received_data = self.ser.read_all()
                    if received_data:
                        all_received_data += received_data
                        start_time = time.time()
                    elif time.time() - start_time > 0.5:
                        break
                    time.sleep(0.1)

                if all_received_data:
                    decoded_str = all_received_data.decode('utf-8', errors='replace')
                    self.process_data(decoded_str)

                time.sleep(0.1)

        except Exception as e:
            print(f"Serial error: {str(e)}")  # 仅打印错误不发送信号
        finally:
            if self.ser and self.ser.is_open:
                self.ser.close()

    def process_data(self, decoded_str):
        start_index = decoded_str.find(':')
        end_index = decoded_str.find('k', start_index)

        if start_index != -1 and end_index != -1:
            extracted_data = decoded_str[start_index + 1:end_index]
            try:
                sensor_value = float(extracted_data)
                self.handle_sensor_data(sensor_value)
            except ValueError:
                pass

    def handle_sensor_data(self, sensor_value):
        if sensor_value > 0.01:
            # 增加数据解析逻辑，确保数据格式符合数据库存储要求
            actual_weight = round(50.0 + sensor_value, 2)  # 解析为两位小数的浮点数
            self.previous_values.append(actual_weight)

            if len(self.previous_values) > 3:
                self.previous_values.pop(0)

            if len(self.previous_values) >= 3:
                stable = all(abs(self.previous_values[i] - self.previous_values[i - 1]) < 0.01
                             for i in range(1, len(self.previous_values)))

                if stable:
                    avg = sum(self.previous_values[-3:]) / 3
                    print(f"接收到的体重数据: {avg}")  # 打印接收到的数据
                    self.final_weight.emit(avg)  # 仅发射最终体重信号
                    self.stop()

    def stop(self):
        self.running = False


# 登录窗口类
class LoginWindow(QtWidgets.QMainWindow):
    # 定义登录成功信号
    login_success = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        # 加载登录界面
        uic.loadUi("signin.ui", self)

        # 初始化界面元素（根据实际设计文件中的对象名称修改）
        self.btn_login = self.findChild(QtWidgets.QPushButton, "sign_in")
        self.input_user = self.findChild(QtWidgets.QLineEdit, "account")
        self.input_pass = self.findChild(QtWidgets.QLineEdit, "password")

        # 连接信号槽
        self.btn_login.clicked.connect(self.on_login_clicked)

    def on_login_clicked(self):
        """登录按钮点击事件处理"""
        # 修改验证逻辑，仅当用户名和密码都为 "1" 时允许登录
        if self.input_user.text() == "1" and self.input_pass.text() == "1":
            self.login_success.emit()
            self.close()
        else:
            QtWidgets.QMessageBox.warning(self, "错误", "用户名或密码错误！")


# 工作线程类 - 用于网络通信
class WorkerThread(QThread):
    finished = pyqtSignal(bool)
    response_received = pyqtSignal(str, str)

    def __init__(self, data, is_auto_mode=False):
        super().__init__()
        self.data = data
        self.is_auto_mode = is_auto_mode
        self.socket = None  # 将 socket 设为成员变量


    def run(self):
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(20)
            self.socket.connect((HOST, PORT))
            
            # 发送数据
            self.socket.sendall(self.data.encode('utf-8'))
            
            # 接收响应（支持混合格式）
            raw_response = self.recv_all(self.socket)
            if raw_response:
                self.process_response(raw_response)
            
            self.finished.emit(True)
        except Exception as e:
            self.response_received.emit("系统", f"通信错误: {str(e)}")
            self.finished.emit(False)
        finally:
            if self.socket:
                self.socket.close()

    def process_response(self, raw_response):
        """处理各种格式的响应"""
        # 尝试解析为JSON
        try:
            json_data = json.loads(raw_response)
            if isinstance(json_data, dict):
                # 标准JSON格式处理
                sender = "绿膳精灵" if self.is_auto_mode else "AI助手"
                content_parts = []
                
                if json_data.get("status") == "success":
                    if "bmi" in json_data:
                        content_parts.append(f"BMI: {json_data['bmi']}")
                    if "recipe" in json_data:
                        content_parts.append(json_data["recipe"])
                    elif "reply" in json_data:
                        content_parts.append(json_data["reply"])
                    content = "\n".join(content_parts)
                else:
                    content = json_data.get("message", "未知错误")
                
                self.response_received.emit(sender, content)
                return
        except json.JSONDecodeError:
            pass
        
        # 非JSON格式处理
        if raw_response.startswith(("BMI:", "UPDATE:", "ERROR:")):
            # 结构化文本格式
            sender = "服务器"
            content = raw_response
        else:
            # 纯文本格式
            sender = "系统"
            content = f"服务器响应:\n{raw_response}"
        
        self.response_received.emit(sender, content)
                
                
    def recv_all(self, sock, buffer_size=1024):
        data = b""
        while True:
            part = sock.recv(buffer_size)
            if not part:  # 明确判断连接关闭
                return None if not data else data.decode('utf-8')
            data += part
            if len(part) < buffer_size:
                return data.decode('utf-8')


# 主窗口类
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        # 加载主界面
        self.ui = uic.loadUi("mainui.ui")  # 加载UI文件
        self.resize(1920, 1080)
        self.setCentralWidget(self.ui)  # 设置中心部件为加载的UI

        # 初始化数据库连接
        self.db_connection = sqlite3.connect("/home/nle/notebook/bianyuan8/warehouse.db")  # 替换为实际的存储路径，例如 SD 卡或内置闪存路径
        self.create_table()  # 新增：创建数据库表

        # 初始化界面元素（根据实际设计文件中的对象名称修改）
        self.btn_logout = self.ui.findChild(QtWidgets.QPushButton, "out")
        self.but_test = self.ui.findChild(QtWidgets.QPushButton, "zksm")
        self.but_warehouse = self.ui.findChild(QtWidgets.QPushButton, "scgj")
        self.but_ask = self.ui.findChild(QtWidgets.QPushButton, "ask")
        self.stackedwidget = self.ui.findChild(QtWidgets.QStackedWidget, "stackedWidget")
        # 初始化摄像头捕获相关元素（根据实际设计文件中的对象名称修改）
        self.video_label = self.ui.findChild(QtWidgets.QLabel, "video")
        self.start_button = self.ui.findChild(QtWidgets.QPushButton, "start")
        self.stop_button = self.ui.findChild(QtWidgets.QPushButton, "stop")
        self.log_textedit = self.ui.findChild(QtWidgets.QPlainTextEdit, "log_show")
        self.send_button = self.ui.findChild(QtWidgets.QPushButton, "connect")
        self.huida = self.ui.findChild(QtWidgets.QTextBrowser, "aianswer")
        self.detected_items = set()  # 初始化检测物品集合
        
        
        #发送数据
        self.chat_input = self.ui.findChild(QtWidgets.QLineEdit, "shuru")
        self.send_button3 = self.ui.findChild(QtWidgets.QPushButton, "fasong")
        self.send_button3.clicked.connect(self.on_send_button_clicked)


        # 新增：找到 shengao 按钮和 height 输入框
        self.shengao_button = self.ui.findChild(QtWidgets.QPushButton, "shengao")
        self.height_input = self.ui.findChild(QtWidgets.QLineEdit, "height")
        # 新增：连接 shengao 按钮的点击事件到槽函数
        self.shengao_button.clicked.connect(self.on_shengao_clicked)
        # 计时器
        self.last_detection_time = {}
        self.detection_interval = 5

        # 新增保质期修改相关控件
        self.sure_button = self.ui.findChild(QtWidgets.QPushButton, "sure")
        self.timechange_input = self.ui.findChild(QtWidgets.QLineEdit, "timechange")
        self.sure_button.clicked.connect(self.update_expiration)

        # 加载保质期配置文件
        self.load_expiration_config()

        # 初始化过期检查定时器
        self.expiration_timer = QTimer()
        self.expiration_timer.timeout.connect(self.check_expiration)
        self.expiration_timer.start(1000)  # 每秒检查一次

        # 初始化仓库数据展示相关元素
        self.scrollContent = self.ui.findChild(QtWidgets.QWidget, "scrollContent")
        # 创建一个QTableWidget并添加到scrollContent中
        self.table_widget = QtWidgets.QTableWidget()
        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.table_widget)
        self.scrollContent.setLayout(layout)
        self.table_widget.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table_widget.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)

        self.table_widget.setColumnCount(3)
        self.table_widget.setHorizontalHeaderLabels(["食材名称", "存入时间", "数量"])  # 修改列标题
        # === 新增代码：设置两列宽度比例（原始代码中的setStretchLastSection需要删除） ===
        header = self.table_widget.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Stretch)  # 第一列（食材名称）自动拉伸
        header.setSectionResizeMode(1, QHeaderView.Stretch)  # 第二列（存入时间）自动拉伸
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)  # 第三列（数量）根据内容调整宽度

        # 启用交替行颜色（必须）
        self.table_widget.setAlternatingRowColors(True)

        # 删除表头背景
        header.setStyleSheet("QHeaderView::section { background-color: transparent; }")

        # 设置全局样式表（替换原有样式表）
        self.table_widget.setStyleSheet("""
            QTableWidget {
                background-color: #ffffff;
                gridline-color: #d0d0d0;
                font: 18px;
                border: 1px solid #d9d9d9;
            }

            /* 表头样式 */
            QHeaderView::section {
                background-color: #ffffff;
                color: #333333;
                font-size: 21px;
                font-weight: bold;
                border: 1px solid #d9d9d9;
                padding: 4px;
            }

            /* 单元格基础样式 */
                QTableWidget::item {
                color: #333333;
                border-bottom: 1px solid #e0e0e0;
                padding: 4px;
            }

            /* 交替行颜色 */
            QTableWidget::item:alternate {
                background-color: #f8f8f8;
            }

            /* 选中行样式 */
            QTableWidget::item:selected {
                background-color: #e1f5fe;
                color: #000000;
            }

            /* 选中行样式 */
            QTableWidget::item[row="0"] {
                background-color: #c8e6c9;  /* 更醒目的颜色用于调试 *
            }

            /* 鼠标悬停效果 */
            QTableWidget::item:hover {
                background-color: #f5f5f5;
            }

            /* 行表头样式 */
            QTableWidget::section:vertical {
                background-color: #ffffff !important;
            }
        """)

        # 初始化删除按钮
        self.shanchu_button = self.ui.findChild(QtWidgets.QPushButton, "shanchu")
        self.shanchu_button.clicked.connect(self.delete_selected_row)
        # 初始化刷新按钮
        self.refresh_button = self.ui.findChild(QtWidgets.QPushButton, "refresh")
        self.refresh_button.clicked.connect(self.refresh_warehouse_data)
        # 添加输入框
        self.enter_line_edit = self.ui.findChild(QtWidgets.QLineEdit, "enter")  # 修改为从UI中查找enter控件
        # 添加添加按钮
        self.add_button = self.ui.findChild(QtWidgets.QPushButton, "add")  # 修改为从UI中查找add控件
        self.add_button.clicked.connect(self.on_add_clicked)  # 连接点击事件到槽函数

        # 日期时间展示
        self.ui.timeLabel.setAlignment(Qt.AlignCenter)
        self.time_timer = QTimer()
        self.time_timer.timeout.connect(self.update_time)
        self.time_timer.start(1000)  # 1秒更新一次

        # 立即显示初始时间
        self.update_time()

        # 初始化视频帧定时器
        self.frame_timer = QTimer()
        self.w, self.h = self.video_label.width(), self.video_label.height()  # 视频显示框宽高
        self.ui.start.clicked.connect(self.detect)  # 若该按键被点击，则调用detect
        self.frame_timer.timeout.connect(self.dece)  # 更新帧
        self.ui.stop.clicked.connect(self.cancel)  # 若该按键被点击，则调用cancel

        # 初始化摄像头
        self.cap = cv2.VideoCapture()
        ret = self.cap.open(0)

        # 连接信号槽
        self.btn_logout.clicked.connect(self.on_logout_clicked)
        self.but_test.clicked.connect(self.display_page1)
        self.but_warehouse.clicked.connect(self.display_page2)
        self.but_ask.clicked.connect(self.display_page3)
        self.send_button.clicked.connect(self.send)
        # 初始化串口模块
        self.init_serial()
        # 摄像头捕获相关信号槽
        # self.start_button.clicked.connect(self.show)
        self.start_button.clicked.connect(self.start_video_capture)
        self.stop_button.clicked.connect(self.stop_video_capture)

        # 设置默认页面索引
        self.stackedwidget.setCurrentIndex(0)

        # 加载仓库数据
        self.load_warehouse_data()

        ret = self.cap.open(0)
        # Create RKNN object
        self.rknn = RKNN(verbose=True)
        # Load RKNN model
        ret = self.rknn.load_rknn(model_path)
        # init runtime environment
        ret = self.rknn.init_runtime(async_mode=True)



    def init_serial(self):
        # 创建串口管理器实例
        self.serial_manager = None
        self.fa_button = self.ui.findChild(QtWidgets.QPushButton, "fa")
        self.chuankou_browser = self.ui.findChild(QtWidgets.QTextBrowser, "chuankou")
        self.fa_button.clicked.connect(self.start_measurement)

    def start_measurement(self):
        # 停止当前测量（如果存在）
        if self.serial_manager and self.serial_manager.isRunning():
            self.serial_manager.stop()
            self.serial_manager.quit()
            self.serial_manager.wait()
        
        # 创建新的测量实例
        self.chuankou_browser.clear()
        self.serial_manager = SerialManager()
        self.serial_manager.final_weight.connect(self.handle_serial_data)  # 修改信号连接到新槽函数
        self.serial_manager.start()

    def handle_serial_data(self, weight):
        try:
            # 修改：将体重数据保留两位小数
            weight = round(weight, 2)
            
            cursor = self.db_connection.cursor()
            # 修改：更新 users 表中用户名为 "Nezha" 且密码为 "1" 的行的 weight 字段
            cursor.execute("UPDATE users SET weight = ? WHERE username = ? AND password = ?", (weight, "Nezha", "1"))
            self.db_connection.commit()
            print(f"数据已存储到数据库: {weight}")
            
            # 新增：计算BMI并更新users表
            cursor.execute("SELECT height FROM users WHERE username = ? AND password = ?", ("Nezha", "1"))
            height_result = cursor.fetchone()
            if height_result and height_result[0]:
                height = height_result[0]
                bmi = round(weight / ((height / 100) ** 2), 2)
                cursor.execute("UPDATE users SET bmi = ? WHERE username = ? AND password = ?", (bmi, "Nezha", "1"))
                self.db_connection.commit()
                print(f"BMI已更新: {bmi}")
            else:
                print("未找到身高数据，无法计算BMI")
            
            # 新增：每次更新后导出用户数据到 TXT 文件
            self.export_user_data_to_txt()
        except sqlite3.Error as e:
            print(f"存储数据失败: {e}")
        
        # 更新 chuankou_browser 控件
        self.display_user_data()

    def display_user_data(self):
        cursor = self.db_connection.cursor()
        cursor.execute("SELECT username, height, weight, bmi FROM users")
        rows = cursor.fetchall()

        # 清空chuankou_browser
        self.chuankou_browser.clear()

        # 展示用户信息
        for row in rows:
            username, height, weight, bmi = row
            # 新增：根据BMI值生成分类
            bmi_category = ""
            if bmi is not None:
                if bmi < 18.5:
                    bmi_category = "偏瘦"
                elif 18.5 <= bmi < 24.9:
                    bmi_category = "正常"
                elif 24.9 <= bmi < 29.9:
                    bmi_category = "超重"
                else:
                    bmi_category = "肥胖"
        
            user_info = f"   {username}\n"
            if height is not None:
                user_info += f"H: {height} cm\n"
            if weight is not None:
                user_info += f"W: {weight} kg\n"
            if bmi_category:
                user_info += f"BMI: {bmi_category}\n\n"
            else:
                user_info += "BMI: 未计算\n\n"
            
            self.chuankou_browser.append(user_info)

    def parse_duration(self, time_str):
        """将时间字符串转换为秒数"""
        pattern = r"(\d+\.?\d*)\s*([dDhHmM]+|min|s|sec)"
        matches = re.findall(pattern, time_str)

        total_seconds = 0.0
        unit_map = {
            'd': 86400, 'D': 86400, '天': 86400,
            'h': 3600, 'H': 3600, '小时': 3600,
            'm': 60, 'M': 60, 'min': 60, '分钟': 60,
            's': 1, 'S': 1, 'sec': 1, '秒': 1
        }

        for value, unit in matches:
            try:
                unit = unit.lower()
                if unit == 'min': unit = 'm'
                if unit == 'sec': unit = 's'
                multiplier = unit_map.get(unit, None)
                if not multiplier:
                    return None
                total_seconds += float(value) * multiplier
            except:
                return None

        return round(total_seconds) if total_seconds > 0 else None

    def load_expiration_config(self):
        """从文件加载保质期配置（秒数存储）"""
        config_path = "expiration_config.json"
        try:
            with open(config_path, "r") as f:
                self.expiration_seconds = json.load(f)
                # 兼容旧版本小时配置
                for k, v in self.expiration_seconds.items():
                    if isinstance(v, int) and v < 1000:  # 假设旧配置存储的是小时
                        self.expiration_seconds[k] = v * 3600
        except (FileNotFoundError, json.JSONDecodeError):
            self.expiration_seconds = {
                "cabbage": 7 * 86400,  # 7天
                "carrot": 3 * 86400,  # 3天
                "potato": 5 * 86400,
                "tomato": 4 * 86400
            }

    def save_expiration_config(self):
        """保存保质期配置到文件（秒数存储）"""
        with open("expiration_config.json", "w") as f:
            json.dump(self.expiration_seconds, f, indent=2)

    def check_expiration(self):
        """检查食材是否过期（兼容秒数存储）"""
        self.ui.lqsp.clear()
        current_time = datetime.now()
        expired_items = []

        for row in range(self.table_widget.rowCount()):
            item_name = self.table_widget.item(row, 0)
            item_time = self.table_widget.item(row, 1)

            if not (item_name and item_time):
                continue

            name = item_name.text()
            stored_time_str = item_time.text()

            try:
                stored_time = datetime.strptime(stored_time_str, "%Y-%m-%d %H:%M:%S")
                # 计算存储秒数
                delta_seconds = (current_time - stored_time).total_seconds()
                max_seconds = self.expiration_seconds.get(name.lower(), 0)

                if max_seconds > 0 and delta_seconds > max_seconds:
                    overdue_seconds = int(delta_seconds - max_seconds)
                    # 格式化为易读的时间
                    days, remainder = divmod(overdue_seconds, 86400)
                    hours, remainder = divmod(remainder, 3600)
                    minutes, seconds = divmod(remainder, 60)
                    time_str = f"{days}天{hours}时{minutes}分{seconds}秒" if days > 0 else \
                        f"{hours}时{minutes}分{seconds}秒"
                    expired_items.append(f"{name} 已过期 {time_str}")
            except ValueError:
                print(f"无效的时间格式: {stored_time_str}")
                continue

        if expired_items:
            self.ui.lqsp.append("\n".join(expired_items))
        else:
            self.ui.lqsp.append("当前没有过期食材")

    # 修改以下方法，添加过期检查
    def on_add_clicked(self):
        name = self.enter_line_edit.text()
        if name:
            current_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            row_count = self.table_widget.rowCount()
            self.table_widget.insertRow(row_count)
            self.table_widget.setItem(row_count, 0, QtWidgets.QTableWidgetItem(name))
            self.table_widget.setItem(row_count, 1, QtWidgets.QTableWidgetItem(current_date))
            self.save_warehouse_data()
            self.enter_line_edit.clear()
            self.check_expiration()  # 添加后立即检查

    def delete_selected_row(self):
        selected_row = self.table_widget.currentRow()
        if selected_row != -1:
            self.table_widget.removeRow(selected_row)
            self.save_warehouse_data()
            self.check_expiration()  # 删除后立即检查

    def load_warehouse_data(self):
        try:
            with open("warehouse_data.txt", "r", encoding="utf-8", errors='replace') as file:
                lines = file.readlines()
                self.table_widget.setRowCount(len(lines))
                for row, line in enumerate(lines):
                    data = line.strip().split(",")
                    if len(data) >= 2:
                        self.table_widget.setItem(row, 0, QtWidgets.QTableWidgetItem(data[0]))
                        self.table_widget.setItem(row, 1, QtWidgets.QTableWidgetItem(data[1]))
                    else:
                        print(f"数据不足: {line.strip()}")
                self.check_expiration()  # 加载数据后检查
        except FileNotFoundError:
            self.table_widget.setRowCount(0)

        # 新增槽函数，处理添加按钮点击事件

    def on_add_clicked(self):
        name = self.enter_line_edit.text()
        if name:
            current_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            # 检查是否已存在相同物品
            for row in range(self.table_widget.rowCount()):
                existing_name = self.table_widget.item(row, 0).text()
                if existing_name == name:
                    # 如果存在，更新数量
                    quantity_item = self.table_widget.item(row, 2)
                    current_quantity = int(quantity_item.text())
                    quantity_item.setText(str(current_quantity + 1))
                    self.save_warehouse_data()
                    self.enter_line_edit.clear()
                    return
            # 如果不存在，新增一行
            row_count = self.table_widget.rowCount()
            self.table_widget.insertRow(row_count)
            self.table_widget.setItem(row_count, 0, QtWidgets.QTableWidgetItem(name))
            self.table_widget.setItem(row_count, 1, QtWidgets.QTableWidgetItem(current_date))
            self.table_widget.setItem(row_count, 2, QtWidgets.QTableWidgetItem("1"))  # 新增“数量”列，默认值为1
            self.save_warehouse_data()
            self.enter_line_edit.clear()

    # 修改：创建数据库表（新增“数量”字段）
    def create_table(self):
        cursor = self.db_connection.cursor()
        cursor.execute('''CREATE TABLE IF NOT EXISTS warehouse (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            quantity INTEGER DEFAULT 1
        )''')
        # 新增用户数据表
        cursor.execute('''CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            password TEXT,
            height REAL,
            weight REAL,
            bmi REAL
        )''')
        #清空用户数据表
        
        # 检查并更新用户名为 "1" 的记录为 "Nezha"
        # cursor.execute("SELECT COUNT(*) FROM users WHERE username = ?", ("1",))
        # count = cursor.fetchone()[0]
        # if count > 0:
        #     cursor.execute("UPDATE users SET username = ? WHERE username = ?", ("Nezha", "1"))
        #     self.db_connection.commit()
        #     print("用户名 '1' 已更新为 'Nezha'")

    # 修改：加载仓库数据（新增“数量”列）
    def load_warehouse_data(self):
        cursor = self.db_connection.cursor()
        cursor.execute("SELECT name, date, quantity FROM warehouse ORDER BY date DESC")
        rows = cursor.fetchall()
        self.table_widget.setRowCount(len(rows))
        for row, data in enumerate(rows):
            self.table_widget.setItem(row, 0, QtWidgets.QTableWidgetItem(data[0]))
            self.table_widget.setItem(row, 1, QtWidgets.QTableWidgetItem(data[1]))
            self.table_widget.setItem(row, 2, QtWidgets.QTableWidgetItem(str(data[2])))  # 新增“数量”列

    # 修改：保存仓库数据（新增“数量”字段）
    def save_warehouse_data(self):
        try:
            cursor = self.db_connection.cursor()
            cursor.execute("DELETE FROM warehouse")  # 清空现有数据
            for row in range(self.table_widget.rowCount()):
                name = self.table_widget.item(row, 0).text()
                date = self.table_widget.item(row, 1).text()
                quantity = self.table_widget.item(row, 2).text()  # 获取“数量”列
                cursor.execute("INSERT INTO warehouse (name, date, quantity) VALUES (?, ?, ?)",
                               (name, date, int(quantity)))
            self.db_connection.commit()
            print("仓库数据保存成功")
        except Exception as e:
            print(f"保存仓库数据失败: {e}")

    # 删除选中的行
    def delete_selected_row(self):
        selected_row = self.table_widget.currentRow()
        if selected_row != -1:
            cursor = self.db_connection.cursor()
            name = self.table_widget.item(selected_row, 0).text()
            cursor.execute("DELETE FROM warehouse WHERE name=?", (name,))
            self.db_connection.commit()
            self.table_widget.removeRow(selected_row)

    # 刷新仓库数据
    def refresh_warehouse_data(self):
        self.load_warehouse_data()

    # 新增方法：将数据库内容导出到TXT文件
    def export_database_to_txt(self):
        cursor = self.db_connection.cursor()
        cursor.execute("SELECT name, date, quantity FROM warehouse ORDER BY date DESC")
        rows = cursor.fetchall()

        # 构造TXT文件内容，新增quantity字段
        txt_content = "Name\tDate\tQuantity\n"
        for row in rows:
            txt_content += f"{row[0]}\t{row[1]}\t{row[2]}\n"

        # 写入TXT文件
        with open("warehouse_data.txt", "w", encoding="utf-8") as file:
            file.write(txt_content)
        print("数据库内容已导出到 warehouse_data.txt")

    def update_expiration(self):
        """更新选中食材的保质期"""
        # 获取选中的行
        selected_row = self.table_widget.currentRow()
        if selected_row == -1:
            QtWidgets.QMessageBox.warning(self, "错误", "请先在表格中选择要修改的食材！")
            return

        # 获取食材名称
        item = self.table_widget.item(selected_row, 0)
        if not item:
            QtWidgets.QMessageBox.warning(self, "错误", "无效的食材数据！")
            return
        food_name = item.text().lower()  # 转换为小写匹配字典

        # 获取并验证输入
        time_input = self.timechange_input.text().strip()
        if not time_input:
            QtWidgets.QMessageBox.warning(self, "错误", "输入不能为空！")
            return

        # 解析时间
        total_seconds = self.parse_duration(time_input)
        if not total_seconds or total_seconds <= 0:
            QtWidgets.QMessageBox.warning(
                self, "错误",
                "无效的时间格式！\n"
                "有效格式示例：\n"
                "• 2d3h → 2天3小时\n"
                "• 1.5d → 1天12小时\n"
                "• 4h5min → 4小时5分钟\n"
                "• 3600s → 1小时"
            )
            return

        # 更新配置
        self.expiration_seconds[food_name] = total_seconds
        self.save_expiration_config()

        # 转换为人性化显示
        days = total_seconds // 86400
        hours = (total_seconds % 86400) // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60

        humanized = []
        if days > 0: humanized.append(f"{int(days)}天")
        if hours > 0: humanized.append(f"{int(hours)}小时")
        if minutes > 0: humanized.append(f"{int(minutes)}分钟")
        if seconds > 0 or not humanized: humanized.append(f"{int(seconds)}秒")

        QtWidgets.QMessageBox.information(
            self, "成功",
            f"{food_name.capitalize()}的保质期已更新为：\n"
            f"{' '.join(humanized)}\n"
            f"（总计 {total_seconds} 秒）"
        )
        self.timechange_input.clear()

        # 清空输入框
        self.timechange_input.clear()

    # 重写closeEvent方法，以便在窗口关闭时保存数据并导出数据库内容
    def closeEvent(self, event):
        # 安全停止串口线程
        if self.serial_manager and self.serial_manager.isRunning():
            self.serial_manager.stop()
            self.serial_manager.quit()
            self.serial_manager.wait()
        super().closeEvent(event)
        self.save_warehouse_data()
        self.export_database_to_txt()  # 新增：自动导出数据库内容
        event.accept()

        self.save_expiration_config()  # 新增：保存保质期配置
        event.accept()

    def show_and_load_data(self):
        self.show()
        self.load_warehouse_data()  # 确保重新登录后加载仓库数据

    # 时间组件
    def update_time(self):
        current_time = QDateTime.currentDateTime()
        # 自定义时间格式
        time_text = current_time.toString("yyyy-MM-dd HH:mm:ss")
        self.ui.timeLabel.setText(time_text)

    # 退出登录按钮点击事件处理
    def on_logout_clicked(self):
        self.close()
        # 重新显示登录窗口
        self.login_window = LoginWindow()
        self.login_window.login_success.connect(self.show)
        self.login_window.show()

    # 点击左侧按钮改变堆叠窗口显示的页面
    def display_page1(self):
        self.stackedwidget.setCurrentIndex(0)

    def display_page2(self):
        self.stackedwidget.setCurrentIndex(1)

    def display_page3(self):
        self.stackedwidget.setCurrentIndex(2)

    def detect(self):
        ret = self.cap.open(0)
        # 参数是0，表示打开笔记本的内置摄像头，参数如果是视频文件路径则打开视频
        time.sleep(1)
        if ret:
            self.ui.log_show.setText("摄像头打开成功！")  # 设置内容，会覆盖之前的内容
            self.ui.log_show.append("开始进行检测！")  # 添加内容，不会覆盖之前的内容
            self.frame_timer.start(30)  # 定时器开始计时每隔30ms停止并重新启动定时器

    def dece(self):
    # 参数是0，表示打开笔记本的内置摄像头，参数如果是视频文件路径则打开视频
        ret, frame = self.cap.read()
        image = frame.copy()
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        img, ratio, (dw, dh) = letterbox(image, new_shape=(img_size, img_size))
        t1 = time.time()
        outputs = self.rknn.inference(inputs=[img])
        t2 = time.time()
        input_data = yolov8_head(outputs, anchors=None, nc=9)
        global classes
        boxes, classes, scores = yolov8_postprocess(input_data, conf_thres=0.7, iou_thres=0.45, max_det=300)

        current_time = datetime.now()
        frame_detections = {}  # 本帧检测到的蔬菜及其数量
    
        if not hasattr(self, 'item_tracker'):
            self.item_tracker = {}  # {item_name: {'count': int, 'first_seen': timestamp}}
    
        # 临时存储当前帧检测到的物品
        current_frame_items = set()

        if boxes is not None:
            for i in range(len(boxes)):
                english_label = label_names[classes[i]]
                current_frame_items.add(english_label)
            
                # 只统计高置信度的检测结果(score > 0.8)
                if scores[i] > 0.8:
                    frame_detections[english_label] = frame_detections.get(english_label, 0) + 1

        # 更新物品跟踪器
        for item in list(self.item_tracker.keys()):
            if item in current_frame_items:
                self.item_tracker[item]['count'] += 1
            else:
                # 如果物品连续3帧未出现，则从跟踪器中移除
                if current_time - self.item_tracker[item]['last_seen'] > timedelta(seconds=1):
                    del self.item_tracker[item]
    
        # 添加新检测到的物品到跟踪器
        for item in current_frame_items:
            if item not in self.item_tracker:
                self.item_tracker[item] = {
                    'count': 1,
                    'first_seen': current_time,
                    'last_seen': current_time
                }
            else:
                self.item_tracker[item]['last_seen'] = current_time

    # 只处理在至少5帧中连续出现的物品
        valid_detections = {}
        for item, info in self.item_tracker.items():
            if info['count'] >= 5:  # 至少连续出现5帧
                valid_detections[item] = frame_detections.get(item, 0)
                
        # 获取数据库中的当前数量
        cursor = self.db_connection.cursor()
        db_quantities = {}
        cursor.execute("SELECT name, quantity FROM warehouse")
        for name, quantity in cursor.fetchall():
            db_quantities[name] = quantity

    # 比较并更新数据库
        for item_name, detected_count in frame_detections.items():
            db_count = db_quantities.get(item_name, 0)
        
        # 只有当检测到的数量与数据库中的数量不同时才更新
            if detected_count != db_count:
                if item_name in db_quantities:
                    # 更新现有记录
                    cursor.execute("UPDATE warehouse SET quantity=?, date=? WHERE name=?",
                                  (detected_count, current_time.strftime("%Y-%m-%d %H:%M:%S"), item_name))
                else:
                # 插入新记录
                    cursor.execute("INSERT INTO warehouse (name, date, quantity) VALUES (?, ?, ?)",
                                  (item_name, current_time.strftime("%Y-%m-%d %H:%M:%S"), detected_count))
    
        self.db_connection.commit()
        self.load_warehouse_data()

        fps = 1 / (t2 - t1)
        print(fps)
        if boxes is not None:
            draw(image, boxes, scores, classes, dw, dh, ratio, label_names)
        frame = cv2.resize(image, (self.w, self.h))
        showImage = QtGui.QImage(frame, self.w, self.h, QtGui.QImage.Format_RGB888)
        self.ui.video.setPixmap(QtGui.QPixmap.fromImage(showImage))

    def update_frame(self):
        ret, frame = self.cap.read()  # 获取新的一帧图片
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # 视频色彩转换回RGB，这样才是现实的颜色
            frame_resized = cv2.resize(frame_rgb, (self.w, self.h))  # 调整图像尺寸
            h, w, ch = frame_resized.shape
            bytes_per_line = ch * w
            qt_image = QtGui.QImage(frame_resized.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
            pixmap = QtGui.QPixmap.fromImage(qt_image)
            scaled_pixmap = pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio)
            self.video_label.setPixmap(scaled_pixmap)

    def cancel(self):
        self.ui.log_show.setText('已关闭！')
        self.video_label.clear()  # 清空视频显示区域
        if self.frame_timer.isActive():
            self.frame_timer.stop()  # 关闭定时器
        if self.cap.isOpened():
            self.cap.release()  # 释放摄像头
        '''
        global classes
        classes = 'q'
'''

    def send_data_to_server(self):
        try:
            with open("warehouse_data.txt", "r", encoding="utf-8", errors='replace') as file:
                lines = file.readlines()
                names = [line.strip().split(",")[0] for line in lines if line.strip().split(",")]
                data = "\n".join(names)
                self.worker_thread = WorkerThread(data)
                self.worker_thread.finished.connect(self.on_worker_finished)
                self.worker_thread.start()
        except FileNotFoundError:
            print("文件未找到")

    def on_worker_finished(self, success):
        if success:
            print("网络操作成功")
        else:
            print("网络操作失败")

    def start_video_capture(self):
        if not self.cap or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                QtWidgets.QMessageBox.warning(self, "警告", "无法打开摄像头！")
                return
            self.frame_timer.start(30)  # 每隔30毫秒更新一次帧
            log_message = f"视频播放开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            self.log_textedit.appendPlainText(log_message)
            self.log_textedit.appendPlainText("开始进行检测！")
        # else:
        #                                                                                                                                                                                                                                                                                                                                                                                                                                                                  QtWidgets.QMessageBox.warning(self, "警告", "摄像头已经在运行！")

    def stop_video_capture(self):
        if self.cap and self.cap.isOpened():
            self.frame_timer.stop()
            self.cap.release()
            self.cap = None
            log_message = f"视频播放结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            self.log_textedit.appendPlainText(log_message)
            self.video_label.clear()

    def send_message_to_server(self, message=None, auto_mode=False):
        """线程安全的发送方法（整合BMI和食材数据）"""
        if not auto_mode and not message:
            QtWidgets.QMessageBox.warning(self, "提示", "请输入消息内容!")
            return

        # 获取当前BMI数据
        cursor = self.db_connection.cursor()
        cursor.execute("SELECT bmi FROM users WHERE username=?", ("Nezha",))
        bmi_result = cursor.fetchone()
        current_bmi = str(bmi_result[0]) if bmi_result and bmi_result[0] else "18"

        # 准备数据（JSON格式）
        if auto_mode:  # 自动模式：发送仓库数据和BMI
            ingredients = self.get_warehouse_ingredients()
            data = {
                "type": "update",
                "bmi": current_bmi,
                "ingredients": ingredients,
                "timestamp": datetime.now().isoformat()
            }
            sender = "用户"
            display_content = f"自动更新：BMI={current_bmi}, 食材={ingredients}"  # 提供默认显示内容
        else:          # 手动模式：发送用户消息
            data =message
            # {
            #     "type": "message",
            #     "content": message,
            #     "bmi": current_bmi,
            #     "timestamp": datetime.now().isoformat()
            # }
            sender = "用户"
            display_content = message

        # 显示发送的消息
        self.display_message(sender, display_content)

        # 启动工作线程（发送JSON字符串）
        self.worker_thread = WorkerThread(json.dumps(data), auto_mode)
        self.worker_thread.response_received.connect(self.display_message)
        self.worker_thread.finished.connect(self.on_network_finished)
        self.worker_thread.start()

    def get_warehouse_ingredients(self):
        """获取仓库食材列表（复用代码）"""
        ingredient_mapping = {
            "cabbage": "卷心菜", "tomato": "番茄",
            "potato": "土豆", "carrot": "胡萝卜",
            "apple": "苹果", "blueberry": "蓝莓",
            "orange": "橙子", "dragonfruit": "火龙果",
            "strawberry": "草莓"
        }

        with sqlite3.connect('warehouse.db') as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM warehouse")
            return [
                ingredient_mapping.get(eng_name[0], eng_name[0])
                for eng_name in cursor.fetchall()
            ]
        
       

    def on_network_finished(self, success):
        """网络操作完成后的处理"""
        if not success:
            self.display_message("系统", "网络操作失败")

    # 兼容旧代码
    def send(self):
        """发送仓库数据（自动模式）"""
        self.send_message_to_server(auto_mode=True)

    def on_send_button_clicked(self):
        """处理用户点击发送按钮"""
        message = self.chat_input.text().strip()
        if message:
            self.send_message_to_server(message=message)
            self.chat_input.clear()


    # 新增方法：安全地在UI线程显示消息
    def display_message(self, sender, message):
        """线程安全的富文本消息显示"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        if message.startswith("BMI:"):
            content = f"<b>健康数据</b>: {message[4:]}"
        elif message.startswith("ERROR:"):
            content = f"<span style='color:red'>{message}</span>"
        elif "\n" in message:
            content = message.replace("\n", "<br>")
        else:
            content = message
        color_map = {
            "用户": "#0d47a1",    # 蓝色
            "绿膳精灵": "#2E7D32", # 绿色

        }

        # 使用QMetaObject.invokeMethod确保线程安全
        QtCore.QMetaObject.invokeMethod(
            self.huida,
            "append",
            QtCore.Qt.QueuedConnection,
            QtCore.Q_ARG(
                str,
                f"""
                <div style="margin:8px; padding:8px 12px; border-radius:8px;
                    text-align: left;">
                    <b style="color:{color_map.get(sender, '#333')}">
                        {sender} <small>{timestamp}</small>
                    </b><br>
                    {message}
                </div>
                """
            )
        )
        # 自动滚动到底部
        QtCore.QMetaObject.invokeMethod(
            self.huida.verticalScrollBar(),
            "setValue",
            QtCore.Qt.QueuedConnection,
            QtCore.Q_ARG(int, self.huida.verticalScrollBar().maximum())
        )

    def export_user_data_to_txt(self):
        """将用户数据导出到txt文件"""
        cursor = self.db_connection.cursor()
        cursor.execute("SELECT username, password, height, weight, bmi FROM users")  # 修改：增加 password 字段
        rows = cursor.fetchall()

        # 构造TXT文件内容，新增 password 列
        txt_content = "Username\tPassword\tHeight(cm)\tWeight(kg)\tBMI\n"  # 修改：添加 Password 列
        for row in rows:
            username, password, height, weight, bmi = row
            txt_content += f"{username}\t{password}\t{height}\t{weight}\t{bmi}\n"  # 修改：添加 password 列

        # 写入TXT文件
        with open("user_data.txt", "w", encoding="utf-8") as file:
            file.write(txt_content)
        print("用户数据已导出到 user_data.txt")

    # 重写closeEvent方法，以便在窗口关闭时保存数据并导出用户数据
    def closeEvent(self, event):
        # 安全停止串口线程
        if self.serial_manager and self.serial_manager.isRunning():
            self.serial_manager.stop()
            self.serial_manager.quit()
            self.serial_manager.wait()
        super().closeEvent(event)
        self.save_warehouse_data()
        self.export_database_to_txt()  # 导出仓库数据
        self.export_user_data_to_txt()  # 新增：导出用户数据
        event.accept()
    def on_shengao_clicked(self):
        """处理 shengao 按钮点击事件，将 height 控件的内容存储到 users 表"""
        try:
            # 获取 height 控件的内容
            height_value = self.height_input.text()
            if not height_value:
                QtWidgets.QMessageBox.warning(self, "错误", "请输入有效的身高值！")
                return

            # 将输入内容转换为浮点数
            try:
                height_value = float(height_value)
            except ValueError:
                QtWidgets.QMessageBox.warning(self, "错误", "请输入有效的数字作为身高值！")
                return

            # 更新 users 表中用户名为 "Nezha" 且密码为 "1" 的行的 height 字段
            cursor = self.db_connection.cursor()
            cursor.execute(
                "UPDATE users SET height = ? WHERE username = ? AND password = ?",
                (height_value, "Nezha", "1")
            )
            self.db_connection.commit()

            # 提示用户更新成功
            QtWidgets.QMessageBox.information(self, "成功", f"身高已更新为 {height_value} cm")
        except sqlite3.Error as e:
            QtWidgets.QMessageBox.critical(self, "错误", f"更新数据库失败: {str(e)}")

if __name__ == "__main__":
    model_path = 'zuishuoguo.rknn'  # 导入模型路径
    img_size = 640  # 训练时的图像尺寸
    label_names = ("apple", "blueberry", "cabbage", "carrot", "dragonfruit", "orange", "potato", "strawberry", "tomato")  # 标签设置

    app = QtWidgets.QApplication(sys.argv)

    # 初始化登录窗口
    login_window = LoginWindow()

    # 创建主窗口实例（暂不显示）
    main_window = MainWindow()

    # 连接登录成功信号
    login_window.login_success.connect(main_window.show_and_load_data)

    # 显示登录窗口
    login_window.show()

    sys.exit(app.exec_())
