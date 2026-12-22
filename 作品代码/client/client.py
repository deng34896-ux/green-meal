import os
import socket
import sys

def run_client():
    HOST = os.environ.get('SERVER_HOST', '127.0.0.1')  # 服务器IP地址
    PORT = int(os.environ.get('SERVER_PORT', '8080'))  # 服务器端口
    
    print("健康食谱推荐客户端")
    print("指令说明:")
    print("1. 设置偏好: 偏好 低糖、高纤维")
    print("2. 设置限制: 限制 无乳制品、无麸质")
    print("3. 设置喜好: 喜欢 苹果、香蕉")
    print("4. 退出系统: exit 或 quit")
    print("-" * 40)
    
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.connect((HOST, PORT))
            print(f"已连接到服务器 {HOST}:{PORT}")
            
            while True:
                # 获取用户输入
                user_input = input("请输入需求或指令: ")
                
                # 发送到服务器
                s.sendall(user_input.encode('utf-8'))
                
                # 处理退出
                if user_input.lower() in ["exit", "quit"]:
                    break
                    
                # 接收服务器响应
                response = s.recv(8192).decode('utf-8')
                print("\n服务器响应:")
                print(response)
                print("-" * 40)
                
        except ConnectionRefusedError:
            print("无法连接到服务器，请确保服务器已启动")
        except Exception as e:
            print(f"发生错误: {str(e)}")
        finally:
            print("客户端已关闭")

if __name__ == "__main__":
    run_client()