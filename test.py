import sys
import os

# 确保路径正确
print(f"当前工作目录: {os.getcwd()}")

try:
    # 尝试导入噪声层包
    from network.noise_layers import Identity, JpegTest, FaceCrop
    print("✅ 基础噪声层导入成功！")
    
    # 尝试导入你新加入的 Deepfake 方法
    #from network.noise_layers import SimSwap, StarGAN
    #print("✅ Deepfake 噪声层导入成功！")
    
    # 实例化测试
    test_layer = Identity()
    print("✅ 类实例化测试通过！")

except Exception as e:
    print(f"❌ 导入失败！错误详情: {e}")