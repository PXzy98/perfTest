# Models 文件夹

这个文件夹用于存放下载的 Qwen 模型。

## 使用方法

### 1. 下载模型到本地

编辑 `download_model.py`，选择你想下载的模型（取消注释对应行）：

```python
# MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"  # 小模型，~6GB，推荐测试用
MODEL_ID = "Qwen/Qwen3-4B"              # 中等模型，~8GB
# MODEL_ID = "Qwen/Qwen3-14B"            # 大模型，~28GB
```

然后运行：
```bash
python download_model.py
```

### 2. 配置 main.py 使用本地模型

下载完成后，在 `main.py` 中修改配置：

```python
CONFIG = {
    "MODEL_PATH": r"C:\Users\xzy19\PycharmProjects\PythonProject\models\Qwen_Qwen3-4B",
    "LOCAL_FILES_ONLY": True,  # 使用本地文件，不再联网下载
    # ... 其他配置
}
```

### 3. 模型文件夹命名规则

- `Qwen/Qwen3-4B` → `Qwen_Qwen3-4B`
- `Qwen/Qwen3-14B` → `Qwen_Qwen3-14B`
- `Qwen/Qwen2.5-3B-Instruct` → `Qwen_Qwen2.5-3B-Instruct`

### 4. 磁盘空间建议

- **Qwen2.5-3B-Instruct**: 约 6GB
- **Qwen3-4B**: 约 8GB  
- **Qwen3-14B**: 约 28GB

建议至少预留模型大小 1.5 倍的磁盘空间。

## 文件结构示例

```
models/
├── README.md (本文件)
├── Qwen_Qwen3-4B/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── ... (其他模型文件)
└── Qwen_Qwen3-14B/
    └── ... (如果下载了 14B 模型)
```

## 优势

✅ **完全离线运行** - 下载一次，随时使用  
✅ **快速加载** - 不需要每次都验证网络  
✅ **版本固定** - 避免模型更新导致的结果变化  
✅ **便于管理** - 所有模型集中在一个文件夹  

## 注意事项

⚠️ 不要手动修改模型文件  
⚠️ 确保有足够的磁盘空间  
⚠️ 第一次下载需要稳定的网络连接  

