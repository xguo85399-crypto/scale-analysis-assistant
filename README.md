# 心理量表数据智能分析助手

这是一个基于 Python 和 Streamlit 的心理量表数据分析网站，适合课程作业、小型问卷调查和量表数据初步检查。

## 在线部署推荐

推荐部署到 Streamlit Community Cloud。部署成功后会得到一个公网网址，老师和同学打开网址即可使用，不需要在本机运行。

### 文件说明

- `app.py`：网站主程序
- `requirements.txt`：Python 依赖
- `packages.txt`：云端中文字体依赖，避免图表中文乱码
- `sample_scale_data.xlsx`：演示数据，可在网站首页下载
- `generate_sample_data.py`：重新生成演示数据的脚本
- `.streamlit/config.toml`：Streamlit 页面配置

### 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Streamlit Community Cloud 发布步骤

1. 注册或登录 GitHub。
2. 新建一个仓库，例如 `scale-analysis-assistant`。
3. 上传本文件夹里的所有文件，注意不要只上传外层文件夹本身，而是让仓库根目录直接包含 `app.py`。
4. 打开 `https://share.streamlit.io/`。
5. 选择 `New app`，连接刚才的 GitHub 仓库。
6. Main file path 填写 `app.py`。
7. 点击 Deploy，等待安装依赖完成。
8. 部署成功后复制网址提交给老师。

### Hugging Face Spaces 备选步骤

1. 登录 Hugging Face。
2. 新建 Space，SDK 选择 Streamlit。
3. 上传本文件夹全部文件。
4. 等待 Space 自动构建，完成后即可得到公开网址。

## 注意事项

本工具仅用于课程展示和初步数据检查，不能替代正式心理测量研究。效度判断仍需要结合理论结构、专家评定和外部标准。
