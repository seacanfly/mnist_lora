#!/usr/bin/env python3

"""
名称：LoRA MNIST 分类器
作者：seacanfly
版本：v1.0
创建时间：2025/08/11
简介：通过MNIST分类器直观地学习了解LoRA与微调
环境要求：
- Python 版本： 3.10
- 依赖包：torch torchvision numpy matplotlib rich
- 参考版本：
    - torch==2.8.0
    - torchvision==0.23.0
    - numpy==2.2.6
    - matplotlib==3.10.5
    - rich==14.1.0
- 硬件要求：cpu
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，避免线程问题
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import io
from PIL import Image
import numpy as np
import os
import sys
import time
import json
from rich import print
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn
import random

# 输出文件夹
os.makedirs('outputs', exist_ok=True)

# ------------------ 全局语言设置 / Global language setting ------------------
current_language = "zh"  # (en: English, zh: 中文, ja: 日本語)

# ------------------ 翻译字典 / Translations ------------------
translations = {
    "en": {
        "menu_title": "===== MNIST Digit Recognition with LoRA =====",
        "menu_options": [
            "0. Exit",
            "1. Train Base Model (base_model.pth)",
            "2. Train LoRA Model (lora_model.pth, lora_only.pth)",
            "3. Test Base Model (base_model.pth)",
            "4. Test LoRA Model (base + LoRA)",
            "5. Compare Base vs LoRA (use both on same samples)",
            "6. Interactive Testing (attach/detach LoRA dynamically)",
            "7. Change Language (current: [green]English[/green])"
        ],
        "language_options": [
            "1. English",
            "2. 简体中文 (Chinese)",
            "3. 日本語 (Japanese)",
            "4. Back to main menu"
        ],
        "exit": "Exiting program.",
        "base_not_found": "⚠️ [red][WARN]Base model not found. Please train base model first.[/red]",
        "lora_not_found": "⚠️ [red][WARN]LoRA model not found. Please train LoRA model first.[/red]",
        "lora_params_not_found": "⚠️ [red][WARN]LoRA parameters not found. Please train LoRA model first.[/red]",
        "full_test": "{model} - Full Test",
        "model_base": "Model Base",
        "model_lora": "Model LoRA",
        "model_with_lora_untrained": "LoRA (untrained)",
        "model_with_lora_trained": "LoRA (trained)",
        "test_base_model": "Test Base Model",
        "test_lora_model": "Test LoRA Model",
        "enter_samples": "Enter number of sample images to display (default 5): ",
        "enter_seed": "Enter integer seed to fix sample selection (press Enter for random): ",
        "show_images": "Show images? (Y/n) [default Y]: ",
        "save_images": "Save images? (y/N) [default N]: ",
        "compare_samples": "Enter number of sample images to display side-by-side (default 5): ",
        "save_stats": "Save statistics to file? (y/N)[default N]: ",
        "stats_saved": "Statistics saved to: {filename}",
        "interactive_instructions": "\nOptions:\n  [t]: Test current image again\n  [l]: Toggle LoRA attachment (current: [green]{status}[/green])\n  [q]: Quit and show final statistics\n  [other]: Next image",
        "current_stats": "CURRENT STATISTICS",
        "total_tests": "Total tests performed: {tests}",
        "unique_images": "Unique images tested: {count}",
        "base_stats": "Base model tests: {tests} (Accuracy: {accuracy:.2f}%)",
        "lora_stats": "LoRA model tests: {tests} (Accuracy: {accuracy:.2f}%)",
        "final_stats": "FINAL STATISTICS",
        "language_set": "Language set to: {lang}",
        "base_model_trained": "Base model trained and saved as 'base_model.pth'",
        "lora_model_trained": "LoRA model trained and saved as 'lora_model.pth'",
        "lora_params_saved": "LoRA-only parameters saved as 'lora_only.pth'",
        "training_base": "===== Training Base Model (brief training to learn features) =====",
        "training_lora": "===== Training LoRA Model =====",
        "using_fixed_seed": "[INFO] Using fixed seed = {seed}",
        "using_random_seed": "[INFO] Using random seed (no fixed seed)",
        "interactive_start": "Starting interactive testing with image index: {idx}",
        "switch_image": "Switched to image index: {idx}",
        "lora_attached": "LoRA attachment {status}",
        "images_displayed": "Images displayed.",
        "accuracy": "{title} - Accuracy: {accuracy:.2f}%",
        "enter_choice": "Enter your choice ({num}): ",
        "select_language": "===== Select Language =====",
        "batch_loss": "Epoch {epoch}, Batch {batch}, Loss: {loss:.4f}",
        "after_epoch": "After Epoch {epoch}",
        "image_saved": "Saved figure: {filename}",
        "compare_saved": "Saved compare figure: {filename}",
        "loading_data": "Loading data...",
        "model_created": "Model created",
        "lora_rank": "Using LoRA rank: {rank}",
        "lora_training": "Training LoRA parameters...",
        "interactive_quit": "Quitting interactive testing",
        "statistics": "Statistics",
        "unique_images_tested": "Unique images tested: {count}",
        "total_tests_performed": "Total tests performed: {tests}",
        "base_accuracy": "Base model accuracy: {accuracy:.2f}%",
        "lora_accuracy": "LoRA model accuracy: {accuracy:.2f}%",
        "image_details": "Image details saved",
        "prediction": "Prediction: {pred}, True: {true}",
        "compare_display": "Image {idx}: True={true}\n  Base pred: {pred_a} ({a_correct})\n  LoRA pred: {pred_b} ({b_correct})",
        "warn_base_classifier_missing": "⚠️ [red]Could not find base classifier weights in base_model.pth; classifier remains randomly initialized.[/red]",
        "after_lora": "After LoRA training:",
        "progress_lora_epoch": "LoRA Epoch {epoch}/{total}",
        "progress_base_epoch": "Base Epoch {epoch}/{total}",
        "invalid_seed_input": "⚠️ [yellow][WARN] Invalid seed input; proceeding with a random seed.[/yellow]",
        "invalid_choice": "⚠️ [yellow][WARN]Invalid input.[/yellow]",
        "invalid_input_using_default": "⚠️ [yellow][WARN]Invalid input for {option}. Using default: {default}[/yellow]"
    },
    "zh": {
        "menu_title": "===== LoRA 手写数字识别 =====",
        "menu_options": [
            "0. 退出",
            "1. 训练 Base 模型（base_model.pth）",
            "2. 训练 LoRA 模型（lora_model.pth，lora_only.pth）",
            "3. 测试 Base 模型（base_model.pth）",
            "4. 测试 LoRA 模型（base + LoRA）",
            "5. 对比 Base 与 LoRA（对同一样本同时使用 Base 与 LoRA 进行对比测试）",
            "6. 交互式测试（动态 附加/移除 LoRA 参数）",
            "7. 更改语言（当前: [green]简体中文[/green]）"
        ],
        "language_options": [
            "1. English (英语)",
            "2. 简体中文 (Chinese)",
            "3. 日本語 (Japanese)",
            "4. 返回主菜单"
        ],
        "exit": "正在退出程序。",
        "base_not_found": "⚠️ [red][警告]未找到 Base 模型，请先训练 Base 模型。[/red]",
        "lora_not_found": "⚠️ [red][警告]未找到 LoRA 模型，请先训练 LoRA 模型。[/red]",
        "lora_params_not_found": "⚠️ [red][警告]未找到 LoRA 参数，请先训练 LoRA 模型。[/red]",
        "full_test": "{model} - 完整测试",
        "model_base": "Base 模型",
        "model_lora": "LoRA 模型",
        "model_with_lora_untrained": "LoRA（未训练）模型",
        "model_with_lora_trained": "LoRA（已训练）模型",
        "test_base_model": "Test Base Model",
        "test_lora_model": "Test LoRA Model",
        "enter_samples": "输入要显示的样本图像数量（默认5）: ",
        "enter_seed": "输入整数种子以固定样本选择（按 Enter 使用随机）: ",
        "show_images": "显示图像？(Y/n) [默认Y]: ",
        "save_images": "保存图像？(y/N) [默认N]: ",
        "compare_samples": "输入要并排显示的样本图像数量（默认5）: ",
        "save_stats": "保存统计信息到文件？(y/N)[默认N]: ",
        "stats_saved": "统计信息已保存至: {filename}",
        "interactive_instructions": "\n选项:\n  [t]: 再次测试当前图像\n  [l]: 切换 LoRA 附加状态 (当前: [green]{status}[/green])\n  [q]: 退出并显示最终统计信息\n  [其他]: 下一张图像\n",
        "current_stats": "当前统计信息",
        "total_tests": "总测试次数: {tests}",
        "unique_images": "唯一图像测试数量: {count}",
        "base_stats": "Base 模型测试: {tests} (准确率: {accuracy:.2f}%)",
        "lora_stats": "LoRA 模型测试: {tests} (准确率: {accuracy:.2f}%)",
        "final_stats": "最终统计信息",
        "language_set": "语言已设置为: {lang}",
        "base_model_trained": "Base 模型已训练并保存为 'base_model.pth'",
        "lora_model_trained": "LoRA 模型已训练并保存为 'lora_model.pth'",
        "lora_params_saved": "LoRA 参数已保存为 'lora_only.pth'",
        "training_base": "===== 训练 Base 模型（简短训练以学习特征） =====",
        "training_lora": "===== 训练 LoRA 模型 =====",
        "using_fixed_seed": "[信息] 使用固定种子 = {seed}",
        "using_random_seed": "[信息] 使用随机种子（无固定种子）",
        "interactive_start": "开始交互式测试，图像索引: {idx}",
        "switch_image": "已切换到图像索引: {idx}",
        "lora_attached": "LoRA 附加状态 {status}",
        "images_displayed": "图像已显示。",
        "accuracy": "{title} - 准确率: {accuracy:.2f}%",
        "enter_choice": "请输入您的选择 ({num}): ",
        "select_language": "===== 选择语言 =====",
        "batch_loss": "周期 {epoch}, 批次 {batch}, 损失: {loss:.4f}",
        "after_epoch": "周期 {epoch} 后",
        "image_saved": "图像已保存: {filename}",
        "compare_saved": "对比图像已保存: {filename}",
        "loading_data": "加载数据中...",
        "model_created": "模型已创建",
        "lora_rank": "使用 LoRA 秩: {rank}",
        "lora_training": "训练 LoRA 参数中...",
        "interactive_quit": "退出交互式测试",
        "statistics": "统计信息",
        "unique_images_tested": "唯一图像测试数量: {count}",
        "total_tests_performed": "总测试次数: {tests}",
        "base_accuracy": "Base 模型准确率: {accuracy:.2f}%",
        "lora_accuracy": "LoRA 模型准确率: {accuracy:.2f}%",
        "image_details": "图像详情已保存",
        "prediction": "预测: {pred}, 实际: {true}",
        "compare_display": "图像 {idx}: 真实标签={true}\n  Base 预测: {pred_a} ({a_correct})\n  LoRA 预测: {pred_b} ({b_correct})",
        "warn_base_classifier_missing": "⚠️ [red]未能在 base_model.pth 中找到 classifier 权重；classifier 将保持随机初始化。[/red]",
        "after_lora": "LoRA 训练完成：",
        "progress_lora_epoch": "LoRA 训练 第 {epoch}/{total} 轮",
        "progress_base_epoch": "Base 训练 第 {epoch}/{total} 轮",
        "invalid_seed_input": "⚠️ [yellow][警告] 种子输入无效，改为使用随机种子。[/yellow]",
        "invalid_choice": "⚠️ [yellow][警告]输入无效。[/yellow]",
        "invalid_input_using_default": "⚠️ [yellow][警告]无效的{option}输入，使用默认值: {default}[/yellow]",
    },
    "ja": {
        "menu_title": "===== LoRA を使った MNIST 認識 =====",
        "menu_options": [
            "0. 終了",
            "1. Base モデルをトレーニング（base_model.pth）",
            "2. LoRA モデルをトレーニング（lora_model.pth、lora_only.pth）",
            "3. Base モデルをテスト（base_model.pth）",
            "4. LoRA モデルをテスト（base + LoRA）",
            "5. Base と LoRA を比較（同じサンプルで両方を使用）",
            "6. インタラクティブテスト（LoRA のアタッチ/デタッチ）",
            "7. 言語変更（現在: [green]日本語[/green]）"
        ],
        "language_options": [
            "1. English (英語)",
            "2. 简体中文 (中国語)",
            "3. 日本語 (Japanese)",
            "4. メインメニューに戻る"
        ],
        "exit": "プログラムを終了します。",
        "base_not_found": "⚠️ [red][警告]Base モデルが見つかりません。まず Base をトレーニングしてください。[/red]",
        "lora_not_found": "⚠️ [red][警告]LoRA モデルが見つかりません。まず LoRA をトレーニングしてください。[/red]",
        "lora_params_not_found": "⚠️ [red][警告]LoRA パラメータが見つかりません。まず LoRA をトレーニングしてください。[/red]",
        "full_test": "{model} - フルテスト",
        "model_base": "Base モデル",
        "model_lora": "LoRA モデル",
        "model_with_lora_untrained": "LoRAモデル（未学習）",
        "model_with_lora_trained": "LoRAモデル（学習済み）",
        "test_base_model": "Test Base Model",
        "test_lora_model": "Test LoRA Model",
        "enter_samples": "表示するサンプル画像の数を入力してください（デフォルト5）: ",
        "enter_seed": "サンプル選択を固定する整数シードを入力してください（Enter でランダム）: ",
        "show_images": "画像を表示しますか？(Y/n) [デフォルトY]: ",
        "save_images": "画像を保存しますか？(y/N) [デフォルトN]: ",
        "compare_samples": "並べて表示するサンプル画像の数を入力してください（デフォルト5）: ",
        "save_stats": "統計情報をファイルに保存しますか？(y/N)[デフォルトN]: ",
        "stats_saved": "統計情報が保存されました: {filename}",
        "interactive_instructions": "\nオプション:\n  [t]: 現在の画像を再テスト\n  [l]: LoRA アタッチメントを切り替え (現在: [green]{status}[/green])\n  [q]: 終了して最終統計を表示\n  [他のキー]: 次の画像",
        "current_stats": "現在の統計情報",
        "total_tests": "合計テスト回数: {tests}",
        "unique_images": "テストされたユニーク画像数: {count}",
        "base_stats": "Base モデルのテスト: {tests} (精度: {accuracy:.2f}%)",
        "lora_stats": "LoRA モデルのテスト: {tests} (精度: {accuracy:.2f}%)",
        "final_stats": "最終統計情報",
        "language_set": "言語を設定しました: {lang}",
        "base_model_trained": "Base モデルをトレーニングし 'base_model.pth' として保存しました",
        "lora_model_trained": "LoRA モデルがトレーニングされ、'lora_model.pth' として保存されました",
        "lora_params_saved": "LoRA パラメータは 'lora_only.pth' として保存されました",
        "training_base": "===== Base モデルのトレーニング（簡易） =====",
        "training_lora": "===== LoRA モデルのトレーニング =====",
        "using_fixed_seed": "[情報] 固定シード = {seed}",
        "using_random_seed": "[情報] ランダムシードを使用（固定なし）",
        "interactive_start": "インタラクティブテストを開始、画像インデックス: {idx}",
        "switch_image": "画像インデックスを切替: {idx}",
        "lora_attached": "LoRA アタッチ状態 {status}",
        "images_displayed": "画像を表示しました。",
        "accuracy": "{title} - 精度: {accuracy:.2f}%",
        "enter_choice": "選択を入力してください ({num}): ",
        "select_language": "===== 言語を選択 =====",
        "batch_loss": "エポック {epoch}, バッチ {batch}, 損失: {loss:.4f}",
        "after_epoch": "エポック {epoch} 後",
        "image_saved": "画像を保存しました: {filename}",
        "compare_saved": "比較画像を保存しました: {filename}",
        "loading_data": "データをロード中...",
        "model_created": "モデルが作成されました",
        "lora_rank": "LoRA ランクを使用: {rank}",
        "lora_training": "LoRA パラメータを学習中...",
        "interactive_quit": "インタラクティブテストを終了します",
        "statistics": "統計情報",
        "unique_images_tested": "ユニーク画像数: {count}",
        "total_tests_performed": "実行された総テスト数: {tests}",
        "base_accuracy": "Base モデルの精度: {accuracy:.2f}%",
        "lora_accuracy": "LoRA モデルの精度: {accuracy:.2f}%",
        "image_details": "画像の詳細を保存しました",
        "prediction": "予測: {pred}, 実際: {true}",
        "compare_display": "画像 {idx}: 正解ラベル={true}\n  Base 予測: {pred_a} ({a_correct})\n  LoRA 予測: {pred_b} ({b_correct})",
        "warn_base_classifier_missing": "⚠️ [red]base_model.pth に classifier の重みが見つかりませんでした。classifier はランダムに初期化されたままです。[/red]",
        "after_lora": "LoRA のトレーニング後：",
        "progress_lora_epoch": "LoRA エポック {epoch}/{total}",
        "progress_base_epoch": "Base エポック {epoch}/{total}",
        "invalid_seed_input": "⚠️ [yellow][警告] 無効なシード入力です。ランダムシードで処理を続行します。[/yellow]",
        "invalid_choice": "⚠️ [yellow][警告]無効な入力です。[/yellow]",
        "invalid_input_using_default": "⚠️ [yellow][警告]{option}の入力が無効です。デフォルト値を使用: {default}[/yellow]",
    }
}

# ------------------ 翻译函数 / Translation helper ------------------
def tr(key, **kwargs):
    if current_language in translations and key in translations[current_language]:
        result = translations[current_language][key]
        if isinstance(result, str):
            try:
                return result.format(**kwargs) if kwargs else result
            except KeyError:
                return result
        return result
    return key

# ------------------ 保存 JSON 函数 / JSON save ------------------
def save_json_serializable(obj, filename):
    d = os.path.dirname(filename)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(filename, 'w') as f:
        json.dump(obj, f, indent=2)

# ------------------ LoRA 全连接层 / LoRA linear layer ------------------
class LoraLinear(nn.Module):
    """
    LoRA 线性层实现
    核心思想: 输出 = 基础线性层输出 + alpha * (x @ A^T) @ B^T
    其中:
      A 形状: (rank, in_features)  低秩矩阵
      B 形状: (out_features, rank) 低秩矩阵
    实现: W' = W + alpha * B A
    
    训练时冻结基础线性层权重，只训练 lora_A 和 lora_B
    """
    def __init__(self, in_features, out_features, rank=1, alpha=1.0):
        super().__init__()
        # 基础线性层（训练LoRA时冻结）
        self.linear = nn.Linear(in_features, out_features)
        # 冻结基础层参数
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

        self.rank = rank
        self.alpha = alpha

        # LoRA 参数 (A 和 B)
        # A: (rank, in_features)
        # B: (out_features, rank)
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        # 初始化: A为small normal, B为zeros
        nn.init.normal_(self.lora_A, mean=0, std=0.01)
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        """
        Forward pass:
        base_output: (batch, out_features)
        lora_adjust: (batch, out_features) computed as (x @ A^T) @ B^T
        返回：base + alpha * adjust
        """
        base_output = self.linear(x)
        # x: (batch, in_features)
        # x @ A.t(): (batch, rank)
        # @ B.t(): (batch, out_features)
        lora_adjust = (x @ self.lora_A.t()) @ self.lora_B.t()
        return base_output + self.alpha * lora_adjust

# ------------------ MNIST数字识别模型 / Simple CNN for MNIST ------------------
class DigitRecognizer(nn.Module):
    """
    MNIST数字识别模型
    用于示范 LoRA：当 use_lora=True 时，最后一层替换为 LoraLinear。
    """
    def __init__(self, use_lora=False, lora_rank=1):
        super().__init__()
        # 特征提取层（卷积+池化）
        self.features = nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(4, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # 分类器层（可选择使用LoRA）
        if use_lora:
            self.classifier = LoraLinear(8 * 7 * 7, 10, rank=lora_rank)
        else:
            self.classifier = nn.Linear(8 * 7 * 7, 10)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# ------------------ 训练 Base 模型/ Train base model ------------------
def train_base_model():
    """训练基础模型（不使用LoRA）"""
    plt.close('all')
    print(tr("training_base"))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    print(tr("loading_data"))
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    print(tr("model_created"))
    model = DigitRecognizer(use_lora=False)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.00001)

    epoch_times = 1
    for epoch in range(epoch_times):
        model.train()
        running_loss = 0.0
        disable = not sys.stdout.isatty()
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            transient=True,
            disable=disable
        ) as progress:
            task = progress.add_task(tr("progress_base_epoch",epoch=epoch + 1,total=epoch_times,), total=len(train_loader))
            for i, (images, labels) in enumerate(train_loader):
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                progress.advance(task, advance=1)

                if (i + 1) % 100 == 0:
                    avg_loss = running_loss / 100
                    progress.console.print(tr("batch_loss", epoch=epoch+1, batch=i+1, loss=avg_loss))
                    running_loss = 0.0
        test_model(model, test_loader, tr("after_epoch", epoch=epoch+1))

    torch.save(model.state_dict(), 'base_model.pth')
    print(tr("base_model_trained"))

    return model, test_loader

# ------------------ 训练 LoRA 模型 / Train LoRA Model ------------------
def train_lora_model(base_model, test_loader, seed=None):
    """
    训练LoRA适配器：
    1. 创建带LoRA层的模型
    2. 加载基础模型权重
    3. 冻结基础层，只训练LoRA参数
    4. 保存完整模型和LoRA单独参数
    """
    plt.close('all')
    lora_rank = 10
    print(tr("lora_rank", rank=lora_rank))
    
    # --- seed 处理（若为 None 则生成随机并打印） ---
    if seed is None:
        seed = int(np.random.randint(0, 2**31 - 1))
    else:
        pass

    # 将 seed 注入各随机源
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 明确显示最终用到的 seed
    print(tr("using_fixed_seed", seed=seed))
    
    # 创建带 LoRA 的模型结构（classifier 为 LoraLinear）
    lora_model = DigitRecognizer(use_lora=True, lora_rank=lora_rank)

    if not os.path.exists('base_model.pth'):
        raise FileNotFoundError(tr("base_not_found"))
    base_state = torch.load('base_model.pth', map_location='cpu')

    # 尝试非严格加载（以填充共享层），随后显式拷贝 classifier 权重
    try:
        lora_model.load_state_dict(base_state, strict=False)
    except Exception:
        # 忽略错误（后面会显式拷贝 classifier 权重）
        pass

    # 尝试从 base_state 中查找 classifier 的权重 key，然后拷贝到 lora_model.classifier.linear
    if 'classifier.weight' in base_state:
        with torch.no_grad():
            lora_model.classifier.linear.weight.data.copy_(base_state['classifier.weight'])
            if 'classifier.bias' in base_state and lora_model.classifier.linear.bias is not None:
                lora_model.classifier.linear.bias.data.copy_(base_state['classifier.bias'])
    elif 'classifier.linear.weight' in base_state:
        with torch.no_grad():
            lora_model.classifier.linear.weight.data.copy_(base_state['classifier.linear.weight'])
            if 'classifier.linear.bias' in base_state and lora_model.classifier.linear.bias is not None:
                lora_model.classifier.linear.bias.data.copy_(base_state['classifier.linear.bias'])
    else:
        # 找不到时提示（并非致命，LoRA 仍可训练，但效果可能受影响）
        print(tr("warn_base_classifier_missing"))

    # 只训练 LoRA 参数（A, B），保持 base 权重冻结
    lora_params = [lora_model.classifier.lora_A, lora_model.classifier.lora_B]
    optimizer = optim.Adam(lora_params, lr=1e-2)
    criterion = nn.CrossEntropyLoss()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    before_title = tr("full_test", model=tr("model_with_lora_untrained"))
    after_title = tr("full_test", model=tr("model_with_lora_trained"))
    print("\n" + tr("training_lora"))
    test_model(lora_model, test_loader, before_title)

    print(tr("lora_training"))
    epoch_times = 10
    for epoch in range(epoch_times):
        lora_model.train()
        running_loss = 0.0
        disable = not sys.stdout.isatty()
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            transient=True,
            disable=disable
        ) as progress:
            task = progress.add_task(tr("progress_lora_epoch",epoch=epoch + 1,total=epoch_times,), total=len(train_loader))
            for i, (images, labels) in enumerate(train_loader):
                optimizer.zero_grad()
                outputs = lora_model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                progress.advance(task, advance=1)

                if (i + 1) % 100 == 0:
                    avg_loss = running_loss / 100
                    progress.console.print(tr("batch_loss", epoch=epoch+1, batch=i+1, loss=avg_loss))
                    running_loss = 0.0
        test_model(lora_model, test_loader, after_title)
        
    print("\n" + tr("after_lora"))
    test_model(lora_model, test_loader, after_title)

    # 保存带 LoRA 的整模型（state_dict）以及仅 LoRA 参数（方便交互式加载）
    torch.save(lora_model.state_dict(), 'lora_model.pth')
    print(tr("lora_model_trained"))

    lora_only_params = {
        'lora_A': lora_model.classifier.lora_A.data,
        'lora_B': lora_model.classifier.lora_B.data
    }
    torch.save(lora_only_params, 'lora_only.pth')
    print(tr("lora_params_saved"))

    return lora_model

# ------------------ 可视化函数 / Visualization helper ------------------
def visualize_prediction(image, label, probabilities, title):
    """
    可视化预测结果：
    - 左侧显示输入图像和真实标签
    - 右侧显示概率分布直方图
    - 正确预测为绿色，错误预测为红色
    """
    lab = int(label)
    probs = np.array(probabilities).ravel()
    pred_label = int(np.argmax(probs))
    is_correct = pred_label == lab

    fig = plt.figure(figsize=(10, 4))
    ax_img = fig.add_subplot(1, 2, 1)
    ax_img.imshow(image.squeeze(), cmap='gray')
    ax_img.set_title(f"Input Image (Label: {lab})")
    ax_img.axis('off')

    ax_bar = fig.add_subplot(1, 2, 2)
    classes = list(range(len(probs)))

    colors = ['blue'] * len(classes)
    colors[lab] = 'green'
    if not is_correct:
        colors[pred_label] = 'red'
    result_symbol = '✓' if is_correct else '✗'
    result_color = 'green' if is_correct else 'red'
    bars = ax_bar.bar(classes, probs, color=colors)
    ax_bar.set_title(f"Pred: {pred_label} ({result_symbol})", color=result_color, fontsize=12)
    ax_bar.set_xlabel('Class')
    ax_bar.set_ylabel('Probability')
    ax_bar.set_ylim(0, 1)
    ax_bar.set_xticks(classes)
    ax_bar.set_xticklabels([str(c) for c in classes])

    fig.suptitle(f"{title} - {'Correct' if is_correct else 'Incorrect'} (Pred: {pred_label}, True: {lab})", fontsize=10)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # 将图形渲染为图像对象
    canvas = FigureCanvasAgg(fig)
    buf = io.BytesIO()
    canvas.print_figure(buf, format='png')
    buf.seek(0)
    img = Image.open(buf)
    
    # 关闭matplotlib图形以释放资源
    plt.close(fig)
    
    return img 

# ------------------ 测试准确率函数 / Compute test accuracy ------------------
def test_model(model, test_loader, title="Model Performance"):
    """评估模型在测试集上的准确率"""
    model.eval()
    correct = 0
    total = 0
    disable = not sys.stdout.isatty()
    with torch.no_grad():
        with Progress(
            TextColumn("[bold]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            transient=True,
            disable=disable
        ) as progress:
            task = progress.add_task(title, total=len(test_loader))
            for images, labels in test_loader:
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += int(labels.size(0))
                correct += int((predicted == labels).sum().item())
                progress.advance(task, advance=1)
    
    accuracy = 100 * correct / total if total > 0 else 0.0
    print(tr("accuracy", title=title, accuracy=accuracy))
    return accuracy

# ------------------ 样本测试函数 / test samples ------------------
def show_n_test_samples(model, test_loader, n=5, title_prefix="Model", seed=None, show_images=True, save_images=False, save_prefix='base'):
    """
    显示N个测试样本的预测结果：
    1. 评估整个测试集准确率
    2. 随机选择n个样本
    3. 可视化每个样本的预测结果
    4. 提供保存结果选项
    """

    test_title = tr("full_test", model=title_prefix)
    test_model(model, test_loader, test_title)
    
    dataset = test_loader.dataset
    total = len(dataset)
    if n <= 0:
        return

    if seed is None:
        seed = int(np.random.randint(0, 2**31 - 1))
    seed_display = int(seed)

    np.random.seed(seed_display)
    torch.manual_seed(seed_display)
    random.seed(seed_display)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_display)

    print(tr("using_fixed_seed", seed=seed_display))

    n_show = min(n, total)
    indices = np.random.choice(total, n_show, replace=False)

    model.eval()
    sample_details = []
    with torch.no_grad():
        for i, idx in enumerate(indices):
            img, true_label = dataset[idx]
            tl = int(true_label)
            out = model(img.unsqueeze(0))
            probs = torch.softmax(out, dim=1).squeeze().cpu().numpy()
            pred_label = int(np.argmax(probs))

            details = {
                'index': int(idx),
                'true_label': tl,
                'predicted_label': pred_label,
                'probabilities': probs.tolist(),
                'is_correct': pred_label == tl
            }
            sample_details.append(details)

            print(tr("prediction", pred=pred_label, true=tl))

            fig = None
            if show_images or save_images:
                title = f"{title_prefix} -seed:{seed_display}-idx:{idx} -Sample:{i+1}/{n_show}"
                img_obj = visualize_prediction(img.numpy(), tl, probs, title)

            if show_images and img_obj is not None:
                img_obj.show(title=f"{title_prefix} - Sample {i+1}/{n_show}")

            if save_images and img_obj is not None:
                tstr = time.strftime("%Y%m%d-%H%M%S")
                fname = f"outputs/{save_prefix}_seed{seed_display}_{tstr}_idx{idx}_sample{i+1}_of{n_show}.png"
                os.makedirs(os.path.dirname(fname), exist_ok=True)
                img_obj.save(fname)
                print(tr("image_saved", filename=fname))

    correct_count = sum(1 for d in sample_details if d['is_correct'])
    accuracy = 100 * correct_count / len(sample_details) if len(sample_details) > 0 else 0.0
    print(f"\n{tr('statistics')}")
    print(tr("unique_images_tested", count=len(sample_details)))
    print(tr("accuracy", title=f"{title_prefix}", accuracy=accuracy))

    save_stats = input(tr("save_stats")).strip().lower()
    if save_stats == 'y':
        tstr = time.strftime("%Y%m%d-%H%M%S")
        filename = f"outputs/{save_prefix}_stats_{tstr}.json"
        save_json_serializable({
            'title': title_prefix,
            'samples': sample_details,
            'accuracy': accuracy,
            'seed': seed_display
        }, filename)
        print(tr("stats_saved", filename=filename))

# ------------------ Base LoRA并列比较显示 / Show compare samples ------------------
def show_n_compare_samples(base_model, lora_model, test_loader, n=5, seed=None, show_images=True, save_images=False):
    """
    并排比较Base模型和LoRA模型：
    1. 左侧显示原始图像
    2. 中间显示Base模型预测
    3. 右侧显示LoRA模型预测
    4. 提供保存结果选项
    """

    test_model(base_model, test_loader, tr("full_test", model=tr("model_base")))
    test_model(lora_model, test_loader, tr("full_test", model=tr("model_lora")))
    
    dataset = test_loader.dataset
    total = len(dataset)
    if n <= 0:
        return

    if seed is None:
        seed = int(np.random.randint(0, 2**31 - 1))
    seed_display = int(seed)

    np.random.seed(seed_display)
    torch.manual_seed(seed_display)
    random.seed(seed_display)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_display)

    print(tr("using_fixed_seed", seed=seed_display))

    n_show = min(n, total)
    indices = np.random.choice(total, n_show, replace=False)
    base_model.eval(); lora_model.eval()
    sample_details = []
    with torch.no_grad():
        for i, idx in enumerate(indices):
            img, true_label = dataset[idx]
            tl = int(true_label)
            out_a = base_model(img.unsqueeze(0))
            out_b = lora_model(img.unsqueeze(0))
            probs_a = torch.softmax(out_a, dim=1).squeeze().cpu().numpy()
            probs_b = torch.softmax(out_b, dim=1).squeeze().cpu().numpy()
            pred_a = int(np.argmax(probs_a))
            pred_b = int(np.argmax(probs_b))

            details = {
                'index': int(idx),
                'true_label': tl,
                'pred_a': pred_a,
                'pred_b': pred_b,
                'a_correct': pred_a == tl,
                'b_correct': pred_b == tl
            }
            sample_details.append(details)

            print(tr("compare_display",
                     idx=idx,
                     true=tl,
                     pred_a=pred_a,
                     a_correct=details['a_correct'],
                     pred_b=pred_b,
                     b_correct=details['b_correct']))

            fig = None
            if show_images or save_images:
                fig, axes = plt.subplots(1, 3, figsize=(12, 3))
                axes[0].imshow(img.squeeze(), cmap='gray')
                axes[0].axis('off')
                axes[0].set_title(f"Label: {tl}")

                classes = list(range(len(probs_a)))

                colors_a = ['blue'] * len(probs_a)
                colors_a[tl] = 'green'
                colors_a[pred_a] = 'green' if pred_a == tl else 'red'

                colors_b = ['blue'] * len(probs_b)
                colors_b[tl] = 'green'
                colors_b[pred_b] = 'green' if pred_b == tl else 'red'

                result_symbol = '✓' if details['a_correct'] else '✗'
                result_color = 'green' if details['a_correct'] else 'red'

                bars_a = axes[1].bar(classes, probs_a, color=colors_a)
                axes[1].set_ylim(0, 1)
                axes[1].set_title(f"Base Pred: {pred_a} ({result_symbol})", color=result_color, fontsize=12)
                axes[1].set_xlabel('Class')
                axes[1].set_ylabel('Probability')
                axes[1].set_xticks(classes)
                axes[1].set_xticklabels([str(c) for c in classes])

                result_symbol = '✓' if details['b_correct'] else '✗'
                result_color = 'green' if details['b_correct'] else 'red'
                bars_b = axes[2].bar(classes, probs_b, color=colors_b)
                axes[2].set_ylim(0, 1)
                axes[2].set_title(f"LoRA Pred: {pred_b} ({result_symbol})", color=result_color, fontsize=12)
                axes[2].set_xlabel('Class')
                axes[2].set_ylabel('Probability')
                axes[2].set_xticks(classes)
                axes[2].set_xticklabels([str(c) for c in classes])

                plt.suptitle(f"Compare -seed: {seed_display} -idx: {idx} -Sample: {i+1}/{n_show}", fontsize=10)
                plt.tight_layout(rect=[0, 0.03, 1, 0.95])
                
            canvas = FigureCanvasAgg(fig)
            buf = io.BytesIO()
            canvas.print_figure(buf, format='png')
            buf.seek(0)
            img_obj = Image.open(buf)
            plt.close(fig)

            if show_images and img_obj is not None:
                img_obj.show(title=f"Compare Models - Sample {i+1}/{n_show}")

            if save_images and img_obj is not None:
                tstr = time.strftime("%Y%m%d-%H%M%S")
                fname = f"outputs/CompareModels_seed{seed_display}_{tstr}_idx{idx}_sample{i+1}_of{n_show}.png"
                os.makedirs(os.path.dirname(fname), exist_ok=True)
                img_obj.save(fname)
                print(tr("compare_saved", filename=fname))

    a_correct = sum(1 for d in sample_details if d['a_correct'])
    b_correct = sum(1 for d in sample_details if d['b_correct'])
    a_acc = 100 * a_correct / len(sample_details) if len(sample_details) > 0 else 0.0
    b_acc = 100 * b_correct / len(sample_details) if len(sample_details) > 0 else 0.0

    print(f"\n{tr('statistics')}")
    print(tr("unique_images_tested", count=len(sample_details)))
    print(tr("base_accuracy", accuracy=a_acc))
    print(tr("lora_accuracy", accuracy=b_acc))

    save_stats = input(tr("save_stats")).strip().lower()
    if save_stats == 'y':
        tstr = time.strftime("%Y%m%d-%H%M%S")
        filename = f"outputs/compare_custom_stats_{tstr}.json"
        save_json_serializable({
            'samples': sample_details,
            'model_base_acc': a_acc,
            'model_lora_acc': b_acc,
            'seed': seed_display
        }, filename)
        print(tr("stats_saved", filename=filename))

# ------------------ 交互式测试 (附加/移除 LoRA)/ Interactive testing (attach/detach LoRA) ------------------
def interactive_testing(test_loader):
    """
    交互式测试功能：
    1. 动态附加/分离LoRA参数
    2. 实时查看预测结果
    3. 记录测试统计信息
    4. 支持保存测试会话
    """
    if not os.path.exists('base_model.pth'):
        print(tr("base_not_found"))
        return
    if not os.path.exists('lora_only.pth'):
        print(tr("lora_params_not_found"))
        return

    # 加载 base model
    model = DigitRecognizer(use_lora=False)
    model.load_state_dict(torch.load('base_model.pth', map_location='cpu'))
    model.eval()

    lora_params = torch.load('lora_only.pth', map_location='cpu')
    lora_classifier = LoraLinear(8 * 7 * 7, 10, rank=10)
    # 把保存的 A、B 载入到新的 LoraLinear 中（不改变 base linear）
    lora_classifier.lora_A.data = lora_params['lora_A']
    lora_classifier.lora_B.data = lora_params['lora_B']

    # 保存原始 classifier，方便 attach/detach 时切换
    original_classifier = model.classifier

    stats = {
        'total_tests': 0,
        'base_tests': 0,
        'lora_tests': 0,
        'base_correct': 0,
        'lora_correct': 0,
        'images_tested': 0,
        'lora_attached': False,
        'current_image_idx': -1,
        'image_stats': {}
    }

    dataset = test_loader.dataset
    total_images = len(dataset)

    session_seed = int(np.random.randint(0, 2**31 - 1))
    np.random.seed(session_seed)
    torch.manual_seed(session_seed)
    random.seed(session_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(session_seed)

    current_idx = int(np.random.randint(0, total_images))
    stats['current_image_idx'] = current_idx
    print(tr("interactive_start", idx=current_idx))
    print(tr("using_fixed_seed", seed=session_seed))

    def update_stats(is_correct):
        if stats['lora_attached']:
            stats['lora_tests'] += 1
            if is_correct:
                stats['lora_correct'] += 1
        else:
            stats['base_tests'] += 1
            if is_correct:
                stats['base_correct'] += 1

    def display_stats():
        base_acc = stats['base_correct']/max(1, stats['base_tests'])*100 if stats['base_tests'] > 0 else 0
        lora_acc = stats['lora_correct']/max(1, stats['lora_tests'])*100 if stats['lora_tests'] > 0 else 0

        print("\n" + "="*50)
        print(tr("current_stats"))
        print("="*50)
        print(tr("total_tests", tests=stats['total_tests']))
        print(tr("unique_images", count=len(stats['image_stats'])))

        if stats['lora_attached']:
            print(tr("base_stats", tests=stats['base_tests'], accuracy=base_acc))
            print(f"[bold green]{tr('lora_stats', tests=stats['lora_tests'], accuracy=lora_acc)} - ✅[/bold green]")
        else:
            print(f"[bold green]{tr('base_stats', tests=stats['base_tests'], accuracy=base_acc)} - ✅[/bold green]")
            print(tr("lora_stats", tests=stats['lora_tests'], accuracy=lora_acc))

    while True:
        img, true_label = dataset[current_idx]
        tl = int(true_label)
        img_batch = img.unsqueeze(0)

        # 切换 Base 与 LoRA 模型
        if stats['lora_attached']:
            model.classifier = lora_classifier
            model_name = "LoRA Model"
        else:
            model.classifier = original_classifier
            model_name = "Base Model"

        with torch.no_grad():
            output = model(img_batch)
            probs = torch.softmax(output, dim=1).squeeze().cpu().numpy()
            pred_label = int(np.argmax(probs))
            is_correct = (pred_label == tl)

        if current_idx not in stats['image_stats']:
            stats['total_tests'] += 1
            stats['image_stats'][current_idx] = {
                'true_label': tl,
                'tests': []
            }

        stats['image_stats'][current_idx]['tests'].append({
            'model': model_name,
            'pred_label': pred_label,
            'correct': bool(is_correct),
            'timestamp': float(time.time())
        })

        update_stats(is_correct)

        title = f"{model_name} -seed:{session_seed}-idx:{current_idx}"
        img_obj = visualize_prediction(img.numpy(), tl, probs, title)
        img_obj.show(title=title)
        
        display_stats()
        print(tr("interactive_instructions", status='On' if stats['lora_attached'] else 'Off'))

        
        choice = input(tr("enter_choice", num="t/l/q")).strip().lower()
        if choice == 't':
            continue
        elif choice == 'l':
            stats['lora_attached'] = not stats['lora_attached']
            print(tr("lora_attached", status=stats['lora_attached']))
        elif choice == 'q':
            print(tr("interactive_quit"))
            break
        else:
            current_idx = int(np.random.randint(0, total_images))
            stats['current_image_idx'] = current_idx
            if current_idx not in stats['image_stats']:
                stats['images_tested'] += 1
                stats['total_tests'] += 1
            print(tr("switch_image", idx=current_idx))

    print("\n" + "="*50)
    print(tr("final_stats"))
    print("="*50)
    print(tr("total_tests", tests=stats['total_tests']))

    base_acc = stats['base_correct']/max(1, stats['base_tests'])*100 if stats['base_tests'] > 0 else 0
    lora_acc = stats['lora_correct']/max(1, stats['lora_tests'])*100 if stats['lora_tests'] > 0 else 0

    print(tr("base_stats", tests=stats['base_tests'], accuracy=base_acc))
    print(tr("lora_stats", tests=stats['lora_tests'], accuracy=lora_acc))
    print(tr("unique_images", count=len(stats['image_stats'])))

    save_stats = input("\n" + tr("save_stats")).strip().lower()
    if save_stats == 'y':
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f"outputs/testing_stats_{timestamp}.json"
        serializable_image_stats = {}
        for idx, info in stats['image_stats'].items():
            serializable_image_stats[int(idx)] = {
                'true_label': int(info['true_label']),
                'tests': info['tests']
            }
        save_data = {
            'summary': {
                'total_tests': stats['total_tests'],
                'base_tests': stats['base_tests'],
                'lora_tests': stats['lora_tests'],
                'base_accuracy': base_acc,
                'lora_accuracy': lora_acc,
                'unique_images': len(stats['image_stats'])
            },
            'image_details': serializable_image_stats,
            'session_seed': session_seed
        }
        save_json_serializable(save_data, filename)
        print(tr("stats_saved", filename=filename))

    return stats

# ------------------ 主菜单 / Main menu ------------------
def main_menu():
    """主菜单"""

    global current_language
    torch.manual_seed(42)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_dataset = datasets.MNIST('./data', train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

    base_model_exists = os.path.exists('base_model.pth')
    lora_model_exists = os.path.exists('lora_model.pth')
    lora_params_exist = os.path.exists('lora_only.pth')

    while True:
        print("\n" + tr("menu_title"))
        for option in tr("menu_options"):
            print(option)

        choice = input(tr("enter_choice", num="0-7")).strip()

        if choice == '0':
            print(tr("exit"))
            break

        elif choice == '1':
            base_model, _ = train_base_model()
            base_model_exists = True

        elif choice == '2':
            if not os.path.exists('base_model.pth'):
                print(tr("base_not_found"))
                continue
            # 提示用户输入固定种子以便复现；回车表示不固定（程序会生成随机 seed 并显示）
            seed_input = input(tr("enter_seed")).strip()
            try:
                seed_val = int(seed_input) if seed_input != '' else None
            except ValueError:
                print(tr("invalid_seed_input"))
                seed_val = None

            lora_model = train_lora_model(None, test_loader, seed=seed_val)
            # 标记文件存在
            lora_model_exists = True
            lora_params_exist = True

        elif choice == '3':
            if not os.path.exists('base_model.pth'):
                print(tr("base_not_found"))
                continue
            base_model = DigitRecognizer(use_lora=False)
            base_model.load_state_dict(torch.load('base_model.pth', map_location='cpu'))
            
            try:
                n_input = input(tr("enter_samples")).strip()
                n = int(n_input) if n_input != '' else 5
            except ValueError:
                n = 5
                print(tr("invalid_input_using_default", option="数字", default=n))
            
            try:
                seed_input = input(tr("enter_seed")).strip()
                seed_val = int(seed_input) if seed_input != '' else None
            except ValueError:
                seed_val = None
                print(tr("invalid_seed_input"))
            
            # 显示图像：默认显示
            show_input = input(tr("show_images")).strip().lower()
            if show_input in ['', 'y', 'yes']:
                show_images = True
            elif show_input in ['n', 'no']:
                show_images = False
            else:
                # 无效输入时使用默认值（显示）
                print(tr("invalid_input_using_default", option="显示图像", default="Y"))
                show_images = True
            
            # 保存图像：默认不保存
            save_input = input(tr("save_images")).strip().lower()
            if save_input in ['y', 'yes']:
                save_images = True
            elif save_input in ['', 'n', 'no']:
                save_images = False
            else:
                # 无效输入时使用默认值（不保存）
                print(tr("invalid_input_using_default", option="保存图像", default="N"))
                save_images = False
            
            show_n_test_samples(base_model, test_loader, n=n,
                                title_prefix=tr("test_base_model"),
                                seed=seed_val,
                                show_images=show_images,
                                save_images=save_images,
                                save_prefix='TestBaseModel')

        elif choice == '4':
            if not os.path.exists('lora_model.pth'):
                print(tr("lora_not_found"))
                continue
            lora_model = DigitRecognizer(use_lora=True, lora_rank=10)
            lora_model.load_state_dict(torch.load('lora_model.pth', map_location='cpu'))
            
            try:
                n_input = input(tr("enter_samples")).strip()
                n = int(n_input) if n_input != '' else 5
            except ValueError:
                n = 5
                print(tr("invalid_input_using_default", option="数字", default=n))
            
            try:
                seed_input = input(tr("enter_seed")).strip()
                seed_val = int(seed_input) if seed_input != '' else None
            except ValueError:
                seed_val = None
                print(tr("invalid_seed_input"))
            
            # 显示图像：默认显示
            show_input = input(tr("show_images")).strip().lower()
            if show_input in ['', 'y', 'yes']:
                show_images = True
            elif show_input in ['n', 'no']:
                show_images = False
            else:
                # 无效输入时使用默认值（显示）
                print(tr("invalid_input_using_default", option="显示图像", default="Y"))
                show_images = True
            
            # 保存图像：默认不保存
            save_input = input(tr("save_images")).strip().lower()
            if save_input in ['y', 'yes']:
                save_images = True
            elif save_input in ['', 'n', 'no']:
                save_images = False
            else:
                # 无效输入时使用默认值（不保存）
                print(tr("invalid_input_using_default", option="保存图像", default="N"))
                save_images = False
            
            show_n_test_samples(lora_model, test_loader, n=n,
                                title_prefix=tr("test_lora_model"),
                                seed=seed_val,
                                show_images=show_images,
                                save_images=save_images,
                                save_prefix='TestLoRAModel')

        elif choice == '5':
            if not os.path.exists('base_model.pth'):
                print(tr("base_not_found"))
                continue
            if not os.path.exists('lora_model.pth'):
                print(tr("lora_not_found"))
                continue
            base_model = DigitRecognizer(use_lora=False)
            base_model.load_state_dict(torch.load('base_model.pth', map_location='cpu'))
            lora_model = DigitRecognizer(use_lora=True, lora_rank=10)
            lora_model.load_state_dict(torch.load('lora_model.pth', map_location='cpu'))
            
            try:
                n_input = input(tr("enter_samples")).strip()
                n = int(n_input) if n_input != '' else 5
            except ValueError:
                n = 5
                print(tr("invalid_input_using_default", option="数字", default=n))
            
            try:
                seed_input = input(tr("enter_seed")).strip()
                seed_val = int(seed_input) if seed_input != '' else None
            except ValueError:
                seed_val = None
                print(tr("invalid_seed_input"))
            
            # 显示图像：默认显示
            show_input = input(tr("show_images")).strip().lower()
            if show_input in ['', 'y', 'yes']:
                show_images = True
            elif show_input in ['n', 'no']:
                show_images = False
            else:
                # 无效输入时使用默认值（显示）
                print(tr("invalid_input_using_default", option="显示图像", default="Y"))
                show_images = True
            
            # 保存图像：默认不保存
            save_input = input(tr("save_images")).strip().lower()
            if save_input in ['y', 'yes']:
                save_images = True
            elif save_input in ['', 'n', 'no']:
                save_images = False
            else:
                # 无效输入时使用默认值（不保存）
                print(tr("invalid_input_using_default", option="保存图像", default="N"))
                save_images = False
            
            show_n_compare_samples(base_model, lora_model, test_loader, n=n,
                                   seed=seed_val,
                                   show_images=show_images,
                                   save_images=save_images)

        elif choice == '6':
            if not os.path.exists('base_model.pth'):
                print(tr("base_not_found"))
                continue
            if not os.path.exists('lora_only.pth'):
                print(tr("lora_params_not_found"))
                continue
            interactive_testing(test_loader)

        elif choice == '7':
            while True:
                print("\n" + tr("select_language"))
                for option in tr("language_options"):
                    print(option)
                lang_choice = input(tr("enter_choice", num="1-4") + ": ").strip()
                if lang_choice == '1':
                    current_language = "en"
                    print(tr("language_set", lang="English"))
                    break
                elif lang_choice == '2':
                    current_language = "zh"
                    print(tr("language_set", lang="中文"))
                    break
                elif lang_choice == '3':
                    current_language = "ja"
                    print(tr("language_set", lang="日本語"))
                    break
                elif lang_choice == '4':
                    break
                else:
                    print(tr("invalid_choice"))
        else:
            print(tr("invalid_choice"))

if __name__ == "__main__":
    main_menu()
