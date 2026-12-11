using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class ModelDetailPage : IWizardPage
    {
        private readonly StackPanel _root;
        private readonly StackPanel _autoPanel;
        private readonly StackPanel _manualPanel;

        // Auto download controls
        private ComboBox _ditCombo;
        private ComboBox _teCombo;
        private ComboBox _vaeCombo;
        private StackPanel _loraCheckPanel;
        private string _catalogStatusText = "正在准备 ModelScope 模型清单...";
        private TextBlock _totalSizeText;
        private Button _downloadBtn;
        private Button _pauseBtn;
        private Button _cancelDlBtn;
        private ProgressBar _dlProgressBar;
        private TextBlock _dlProgressText;
        private TextBlock _dlSpeedText;

        // Manual path controls
        private TextBox _ditPathBox;
        private TextBox _tePathBox;
        private TextBox _vaePathBox;
        private TextBox _loraDirBox;
        private TextBox _editLoraPathBox;
        private TextBlock _ditBadgeText;
        private Border _ditBadge;
        private TextBlock _teBadgeText;
        private Border _teBadge;
        private TextBlock _vaeBadgeText;
        private Border _vaeBadge;
        private TextBlock _loraBadgeText;
        private Border _loraBadge;
        private TextBlock _editLoraBadgeText;
        private Border _editLoraBadge;
        private Button _dlEditLoraBtn;
        private TextBlock _dlEditLoraStatusText;
        private TextBlock _manualSummaryText;

        private SetupState _state;
        private IWizardHost _host;
        private bool _isDownloading;
        private CancellationTokenSource _dlCts;
        private ModelDownloader _downloader;
        private readonly List<CheckBox> _loraChecks = new List<CheckBox>();

        public string StepTitle { get { return "模型配置"; } }
        public string PageTitle
        {
            get
            {
                return (_state != null && _state.ModelMode == ModelConfigMode.ManualPaths)
                    ? "选择本地模型路径"
                    : "从 ModelScope 下载模型";
            }
        }
        public string PageSubtitle
        {
            get
            {
                return (_state != null && _state.ModelMode == ModelConfigMode.ManualPaths)
                    ? "为 DiT、文本编码器、VAE 与 LoRA 指定文件或目录"
                    : "选择要下载的模型版本并开始下载";
            }
        }
        public string NextButtonText { get { return "下一步"; } }
        public bool CanGoBack { get { return !_isDownloading; } }
        public bool CanGoNext { get { return !_isDownloading; } }
        public bool IsBusy { get { return _isDownloading; } }
        public UIElement View { get { return _root; } }

        public ModelDetailPage()
        {
            _root = new StackPanel();
            _autoPanel = BuildAutoPanel();
            _manualPanel = BuildManualPanel();
            _root.Children.Add(_autoPanel);
            _root.Children.Add(_manualPanel);
        }

        private StackPanel BuildAutoPanel()
        {
            StackPanel panel = new StackPanel();

            // Card 1: Core models
            StackPanel coreCard = new StackPanel();
            StackPanel coreHead = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 10) };
            coreHead.Children.Add(FluentTheme.CreateText("核心模型", 13.5, true));
            coreHead.Children.Add(FluentTheme.CreateHelpButton("ModelScope 模型清单说明", () => _catalogStatusText));
            coreCard.Children.Add(coreHead);

            _ditCombo = AddModelSelectorRow(coreCard, "扩散模型 (DiT)", "扩散模型 (DiT) 说明",
                "MOSS-Image 主模型。\n• int8_convrot: 量化版，显存占用低且速度快（推荐）\n• bf16: 全精度，画质最佳但需更大显存");
            _teCombo = AddModelSelectorRow(coreCard, "文本编码器 (TE)", "文本编码器 (Qwen3.5-9B) 说明",
                "• w4a8_gptq: 推荐 8–12 GB 显存\n• int8_convrot: 均衡画质与显存\n• bf16: 全精度，需 20 GB+ 显存/内存");
            _vaeCombo = AddModelSelectorRow(coreCard, "VAE 解码器", "VAE 解码器 (FLUX.2) 说明",
                "• flux2-vae_small.safetensors: 轻量 FLUX.2 VAE（推荐）\n• flux2-vae.safetensors: 标准版");
            panel.Children.Add(FluentTheme.CreateCard(coreCard, new Thickness(16, 14, 16, 10), new Thickness(0, 0, 0, 12)));

            // Card 2: Edit & Optional LoRAs
            StackPanel loraCard = new StackPanel();
            StackPanel loraHead = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 8) };
            loraHead.Children.Add(FluentTheme.CreateText("图像编辑与可选 LoRA", 13.5, true));
            loraHead.Children.Add(FluentTheme.CreateHelpButton("编辑与可选 LoRA 说明",
                "• 官方编辑 LoRA 默认勾选，下载至 models\\edit_loras，用于启用「编辑 Edit」工作区。\n" +
                "• 其余风格/控制 LoRA 为可选项，下载至 models\\loras。"));
            loraCard.Children.Add(loraHead);
            _loraCheckPanel = new StackPanel();
            loraCard.Children.Add(_loraCheckPanel);
            panel.Children.Add(FluentTheme.CreateCard(loraCard, new Thickness(16, 12, 16, 12), new Thickness(0, 0, 0, 12)));

            // Card 3: Download action & progress
            StackPanel dlCard = new StackPanel();
            Grid actionRow = new Grid { Margin = new Thickness(0, 0, 0, 6) };
            actionRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            actionRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            actionRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            actionRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            _totalSizeText = FluentTheme.CreateText("预计下载大小: --", 13, true);
            _totalSizeText.VerticalAlignment = VerticalAlignment.Center;
            actionRow.Children.Add(_totalSizeText);

            _downloadBtn = new Button { Content = "开始下载模型", Margin = new Thickness(8, 0, 0, 0) };
            _downloadBtn.SetResourceReference(FrameworkElement.StyleProperty, "AccentButtonStyle");
            _downloadBtn.Click += (s, e) => StartDownload();
            Grid.SetColumn(_downloadBtn, 1);
            actionRow.Children.Add(_downloadBtn);

            _pauseBtn = new Button { Content = "暂停", Margin = new Thickness(6, 0, 0, 0), Visibility = Visibility.Collapsed };
            _pauseBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            _pauseBtn.Click += (s, e) => TogglePause();
            Grid.SetColumn(_pauseBtn, 2);
            actionRow.Children.Add(_pauseBtn);

            _cancelDlBtn = new Button { Content = "取消", Margin = new Thickness(6, 0, 0, 0), Visibility = Visibility.Collapsed };
            _cancelDlBtn.SetResourceReference(FrameworkElement.StyleProperty, "SubtleButtonStyle");
            _cancelDlBtn.Click += (s, e) => CancelDownload();
            Grid.SetColumn(_cancelDlBtn, 3);
            actionRow.Children.Add(_cancelDlBtn);

            dlCard.Children.Add(actionRow);

            _dlProgressBar = new ProgressBar { Minimum = 0, Maximum = 100, Value = 0, Margin = new Thickness(0, 6, 0, 6), Visibility = Visibility.Collapsed };
            _dlProgressBar.SetResourceReference(FrameworkElement.StyleProperty, "FluentProgressBarStyle");
            dlCard.Children.Add(_dlProgressBar);

            Grid progInfo = new Grid { Visibility = Visibility.Collapsed };
            progInfo.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            progInfo.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            _dlProgressText = FluentTheme.CreateText("", 12, false, "TextSecondaryBrush");
            _dlSpeedText = FluentTheme.CreateText("", 12, true, "AccentBrush");
            Grid.SetColumn(_dlSpeedText, 1);
            progInfo.Children.Add(_dlProgressText);
            progInfo.Children.Add(_dlSpeedText);
            _dlProgressBar.Tag = progInfo;
            dlCard.Children.Add(progInfo);

            panel.Children.Add(FluentTheme.CreateCard(dlCard, new Thickness(16, 12, 16, 12), new Thickness(0, 0, 0, 6)));
            return panel;
        }

        private ComboBox AddModelSelectorRow(StackPanel parent, string label, string helpTitle, string helpBody)
        {
            Grid row = new Grid { Margin = new Thickness(0, 0, 0, 10) };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(165) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            StackPanel lblWrap = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            lblWrap.Children.Add(FluentTheme.CreateText(label, 13, true));
            lblWrap.Children.Add(FluentTheme.CreateHelpButton(helpTitle, helpBody));
            row.Children.Add(lblWrap);

            ComboBox cb = new ComboBox
            {
                Height = 34,
                FontSize = 12.5,
                VerticalContentAlignment = VerticalAlignment.Center
            };
            cb.SelectionChanged += (s, e) => UpdateTotalSize();
            Grid.SetColumn(cb, 1);
            row.Children.Add(cb);
            parent.Children.Add(row);
            return cb;
        }

        private StackPanel BuildManualPanel()
        {
            StackPanel panel = new StackPanel { Visibility = Visibility.Collapsed };

            // Top helper bar
            Grid topBar = new Grid { Margin = new Thickness(0, 0, 0, 12) };
            topBar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            topBar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel leftLbl = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            _manualSummaryText = FluentTheme.CreateText("本地模型路径", 13, true);
            leftLbl.Children.Add(_manualSummaryText);
            leftLbl.Children.Add(FluentTheme.CreateHelpButton("路径选择说明",
                "• DiT / TE / VAE 均可选择具体文件或所在文件夹。\n" +
                "• 若已有 ComfyUI，可点击右侧按钮一键导入其 models 目录。\n" +
                "• LoRA 留空时默认使用安装目录下的 models\\loras。"));
            topBar.Children.Add(leftLbl);

            Button importComfyBtn = new Button { Content = "一键导入 ComfyUI models 目录..." };
            importComfyBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            importComfyBtn.Click += (s, e) => ImportComfyUiDir();
            Grid.SetColumn(importComfyBtn, 1);
            topBar.Children.Add(importComfyBtn);
            panel.Children.Add(topBar);

            _ditPathBox = AddManualModelCard(
                panel,
                "扩散模型 (DiT)",
                "支持的格式: .safetensors / .gguf（如 moss_image_sft_int8_convrot.safetensors 或 Q4_K_M.gguf）",
                true,
                "选择 DiT 模型文件 (.safetensors / .gguf)",
                "选择 DiT 模型文件夹",
                new[] { new NativeMethods.COMDLG_FILTERSPEC { pszName = "模型文件 (*.safetensors;*.gguf)", pszSpec = "*.safetensors;*.gguf" } },
                out _ditBadge,
                out _ditBadgeText);

            _tePathBox = AddManualModelCard(
                panel,
                "文本编码器 (TE)",
                "支持 .safetensors（Qwen3.5-9B，如 qwen3.5_9b_w4a8_gptq.safetensors）",
                true,
                "选择 Qwen3.5-9B 文本编码器文件 (.safetensors)",
                "选择文本编码器文件夹",
                new[] { new NativeMethods.COMDLG_FILTERSPEC { pszName = "Safetensors (*.safetensors)", pszSpec = "*.safetensors" } },
                out _teBadge,
                out _teBadgeText);

            _vaePathBox = AddManualModelCard(
                panel,
                "VAE 解码器",
                "支持 .safetensors（推荐 FLUX.2 VAE Small，如 flux2-vae_small.safetensors）",
                true,
                "选择 FLUX.2 VAE 文件 (.safetensors)",
                "选择 VAE 文件夹",
                new[] { new NativeMethods.COMDLG_FILTERSPEC { pszName = "Safetensors (*.safetensors)", pszSpec = "*.safetensors" } },
                out _vaeBadge,
                out _vaeBadgeText);

            _loraDirBox = AddManualModelCard(
                panel,
                "LoRA 目录（可选）",
                "支持递归扫描子目录与同名预览图；若留空则默认使用安装目录下的 models\\loras。",
                false,
                null,
                "选择 LoRA 根目录",
                null,
                out _loraBadge,
                out _loraBadgeText);

            _editLoraPathBox = AddManualModelCard(
                panel,
                "编辑 / 参考 LoRA（可选）",
                "可选择官方编辑 LoRA 文件（如 moss_image_edit_lora_rank_64_bf16.safetensors）或专用 edit_loras 目录。\n若本地尚未下载，可点击下方按钮直接下载官方编辑 LoRA 到 models\\edit_loras。",
                true,
                "选择编辑 LoRA 文件 (.safetensors)",
                "选择编辑 LoRA 目录",
                new[] { new NativeMethods.COMDLG_FILTERSPEC { pszName = "Safetensors (*.safetensors)", pszSpec = "*.safetensors" } },
                out _editLoraBadge,
                out _editLoraBadgeText);

            // Inline shortcut bar for downloading official edit LoRA or clearing
            Grid editActionBar = new Grid { Margin = new Thickness(0, -4, 0, 8) };
            editActionBar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            editActionBar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            editActionBar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            _dlEditLoraBtn = new Button { Content = "下载官方编辑 LoRA (~284 MB)", Margin = new Thickness(0, 0, 10, 0) };
            _dlEditLoraBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
            _dlEditLoraBtn.Click += (s, e) => DownloadEditLoraInline();
            editActionBar.Children.Add(_dlEditLoraBtn);

            _dlEditLoraStatusText = FluentTheme.CreateText("", 11.5, false, "TextSecondaryBrush");
            _dlEditLoraStatusText.VerticalAlignment = VerticalAlignment.Center;
            Grid.SetColumn(_dlEditLoraStatusText, 1);
            editActionBar.Children.Add(_dlEditLoraStatusText);

            Button clearEditBtn = new Button { Content = "清空" };
            clearEditBtn.SetResourceReference(FrameworkElement.StyleProperty, "SubtleButtonStyle");
            clearEditBtn.Click += (s, e) => { _editLoraPathBox.Text = ""; };
            Grid.SetColumn(clearEditBtn, 2);
            editActionBar.Children.Add(clearEditBtn);

            panel.Children.Add(editActionBar);

            return panel;
        }

        private TextBox AddManualModelCard(
            StackPanel parent,
            string title,
            string helpDetail,
            bool allowFileAndFolder,
            string fileTitle,
            string folderTitle,
            NativeMethods.COMDLG_FILTERSPEC[] filters,
            out Border badge,
            out TextBlock badgeText)
        {
            StackPanel cardContent = new StackPanel();

            Grid head = new Grid { Margin = new Thickness(0, 0, 0, 8) };
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            head.Children.Add(FluentTheme.CreateText(title, 13.5, true));
            Grid helpBtn = FluentTheme.CreateHelpButton(title + " 说明", helpDetail);
            Grid.SetColumn(helpBtn, 1);
            head.Children.Add(helpBtn);

            badgeText = new TextBlock { Text = "未选择", FontSize = 11.5, FontWeight = FontWeights.SemiBold };
            badgeText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondaryBrush");
            badge = new Border
            {
                CornerRadius = new CornerRadius(4),
                Padding = new Thickness(8, 2, 8, 2),
                Child = badgeText
            };
            badge.SetResourceReference(Border.BackgroundProperty, "SubtleHoverBrush");
            Grid.SetColumn(badge, 3);
            head.Children.Add(badge);
            cardContent.Children.Add(head);

            Grid row = new Grid();
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            TextBox tb = new TextBox();
            tb.SetResourceReference(FrameworkElement.StyleProperty, "FluentTextBoxStyle");
            tb.TextChanged += (s, e) => RefreshManualValidation();
            row.Children.Add(tb);

            if (allowFileAndFolder)
            {
                Button fileBtn = new Button { Content = "选文件...", Margin = new Thickness(8, 0, 0, 0) };
                fileBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
                fileBtn.Click += (s, e) =>
                {
                    IntPtr hwnd = _host != null ? _host.WindowHandle : IntPtr.Zero;
                    string init = string.IsNullOrEmpty(tb.Text) ? null : (Directory.Exists(tb.Text) ? tb.Text : Path.GetDirectoryName(tb.Text));
                    string picked = NativeMethods.PickFile(hwnd, fileTitle, init, filters);
                    if (!string.IsNullOrEmpty(picked)) tb.Text = picked;
                };
                Grid.SetColumn(fileBtn, 1);
                row.Children.Add(fileBtn);

                Button dirBtn = new Button { Content = "选目录...", Margin = new Thickness(6, 0, 0, 0) };
                dirBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
                dirBtn.Click += (s, e) =>
                {
                    IntPtr hwnd = _host != null ? _host.WindowHandle : IntPtr.Zero;
                    string init = string.IsNullOrEmpty(tb.Text) ? null : (Directory.Exists(tb.Text) ? tb.Text : Path.GetDirectoryName(tb.Text));
                    string picked = NativeMethods.PickFolder(hwnd, folderTitle, init);
                    if (!string.IsNullOrEmpty(picked)) tb.Text = picked;
                };
                Grid.SetColumn(dirBtn, 2);
                row.Children.Add(dirBtn);
            }
            else
            {
                Button dirBtn = new Button { Content = "选目录...", Margin = new Thickness(8, 0, 0, 0) };
                dirBtn.SetResourceReference(FrameworkElement.StyleProperty, "StandardButtonStyle");
                dirBtn.Click += (s, e) =>
                {
                    IntPtr hwnd = _host != null ? _host.WindowHandle : IntPtr.Zero;
                    string picked = NativeMethods.PickFolder(hwnd, folderTitle, tb.Text);
                    if (!string.IsNullOrEmpty(picked)) tb.Text = picked;
                };
                Grid.SetColumn(dirBtn, 1);
                row.Children.Add(dirBtn);

                Button clearBtn = new Button { Content = "清空", Margin = new Thickness(6, 0, 0, 0) };
                clearBtn.SetResourceReference(FrameworkElement.StyleProperty, "SubtleButtonStyle");
                clearBtn.Click += (s, e) => tb.Text = "";
                Grid.SetColumn(clearBtn, 2);
                row.Children.Add(clearBtn);
            }

            cardContent.Children.Add(row);
            parent.Children.Add(FluentTheme.CreateCard(cardContent, new Thickness(14, 11, 14, 11), new Thickness(0, 0, 0, 10)));
            return tb;
        }

        private void ImportComfyUiDir()
        {
            IntPtr hwnd = _host != null ? _host.WindowHandle : IntPtr.Zero;
            string picked = NativeMethods.PickFolder(hwnd, "选择 ComfyUI 的 models 目录", null);
            if (string.IsNullOrEmpty(picked)) return;

            string dit = Path.Combine(picked, "diffusion_models");
            string unet = Path.Combine(picked, "unet");
            string te = Path.Combine(picked, "text_encoders");
            string clip = Path.Combine(picked, "clip");
            string vae = Path.Combine(picked, "vae");
            string loras = Path.Combine(picked, "loras");

            if (Directory.Exists(dit)) _ditPathBox.Text = dit;
            else if (Directory.Exists(unet)) _ditPathBox.Text = unet;

            if (Directory.Exists(te)) _tePathBox.Text = te;
            else if (Directory.Exists(clip)) _tePathBox.Text = clip;

            if (Directory.Exists(vae)) _vaePathBox.Text = vae;
            if (Directory.Exists(loras)) _loraDirBox.Text = loras;

            string editLorasDir = Path.Combine(picked, "edit_loras");
            string foundEditFile = ProbeEditLoraFile(editLorasDir);
            if (string.IsNullOrEmpty(foundEditFile)) foundEditFile = ProbeEditLoraFile(loras);
            if (!string.IsNullOrEmpty(foundEditFile))
            {
                _editLoraPathBox.Text = foundEditFile;
            }
            else if (Directory.Exists(editLorasDir))
            {
                _editLoraPathBox.Text = editLorasDir;
            }
        }

        private static string ProbeEditLoraFile(string dir)
        {
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir)) return "";
            try
            {
                string[] files = Directory.GetFiles(dir, "moss_image_edit*.safetensors", SearchOption.AllDirectories);
                if (files != null && files.Length > 0) return files[0];
            }
            catch { }
            return "";
        }

        private void RefreshManualValidation()
        {
            if (_state == null) return;
            UpdateModelBadge(_ditPathBox.Text, _ditBadge, _ditBadgeText, ".safetensors", ".gguf");
            UpdateModelBadge(_tePathBox.Text, _teBadge, _teBadgeText, ".safetensors");
            UpdateModelBadge(_vaePathBox.Text, _vaeBadge, _vaeBadgeText, ".safetensors");

            string lora = (_loraDirBox.Text ?? "").Trim();
            if (string.IsNullOrEmpty(lora))
            {
                _loraBadgeText.Text = "使用默认 models\\loras";
                _loraBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "InfoBrush");
                _loraBadge.SetResourceReference(Border.BackgroundProperty, "InfoBgBrush");
            }
            else if (Directory.Exists(lora))
            {
                _loraBadgeText.Text = "目录有效";
                _loraBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SuccessBrush");
                _loraBadge.SetResourceReference(Border.BackgroundProperty, "SuccessBgBrush");
            }
            else
            {
                _loraBadgeText.Text = "目录不存在";
                _loraBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "WarningBrush");
                _loraBadge.SetResourceReference(Border.BackgroundProperty, "WarningBgBrush");
            }

            string editLora = (_editLoraPathBox.Text ?? "").Trim();
            if (string.IsNullOrEmpty(editLora))
            {
                _editLoraBadgeText.Text = "使用默认 models\\edit_loras";
                _editLoraBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "InfoBrush");
                _editLoraBadge.SetResourceReference(Border.BackgroundProperty, "InfoBgBrush");
            }
            else if (File.Exists(editLora))
            {
                _editLoraBadgeText.Text = "已选编辑 LoRA";
                _editLoraBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SuccessBrush");
                _editLoraBadge.SetResourceReference(Border.BackgroundProperty, "SuccessBgBrush");
            }
            else if (Directory.Exists(editLora))
            {
                int cnt = ConfigIniWriter.ScanModelCount(editLora, ".safetensors");
                _editLoraBadgeText.Text = cnt > 0 ? string.Format("目录内含 {0} 个模型", cnt) : "目录有效（空）";
                _editLoraBadgeText.SetResourceReference(TextBlock.ForegroundProperty, cnt > 0 ? "SuccessBrush" : "InfoBrush");
                _editLoraBadge.SetResourceReference(Border.BackgroundProperty, cnt > 0 ? "SuccessBgBrush" : "InfoBgBrush");
            }
            else
            {
                _editLoraBadgeText.Text = "路径无效";
                _editLoraBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "WarningBrush");
                _editLoraBadge.SetResourceReference(Border.BackgroundProperty, "WarningBgBrush");
            }
        }

        private static void UpdateModelBadge(string rawPath, Border badge, TextBlock badgeText, params string[] exts)
        {
            string p = (rawPath ?? "").Trim();
            if (string.IsNullOrEmpty(p))
            {
                badgeText.Text = "未选择";
                badgeText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondaryBrush");
                badge.SetResourceReference(Border.BackgroundProperty, "SubtleHoverBrush");
                return;
            }
            if (File.Exists(p))
            {
                badgeText.Text = "已选文件";
                badgeText.SetResourceReference(TextBlock.ForegroundProperty, "SuccessBrush");
                badge.SetResourceReference(Border.BackgroundProperty, "SuccessBgBrush");
                return;
            }
            if (Directory.Exists(p))
            {
                int cnt = ConfigIniWriter.ScanModelCount(p, exts);
                if (cnt > 0)
                {
                    badgeText.Text = string.Format("目录内含 {0} 个模型", cnt);
                    badgeText.SetResourceReference(TextBlock.ForegroundProperty, "SuccessBrush");
                    badge.SetResourceReference(Border.BackgroundProperty, "SuccessBgBrush");
                }
                else
                {
                    badgeText.Text = "目录内未发现模型";
                    badgeText.SetResourceReference(TextBlock.ForegroundProperty, "WarningBrush");
                    badge.SetResourceReference(Border.BackgroundProperty, "WarningBgBrush");
                }
                return;
            }
            badgeText.Text = "路径无效";
            badgeText.SetResourceReference(TextBlock.ForegroundProperty, "ErrorBrush");
            badge.SetResourceReference(Border.BackgroundProperty, "ErrorBgBrush");
        }

        public void OnEnter(SetupState state, IWizardHost host)
        {
            _state = state;
            _host = host;

            bool isManual = state.ModelMode == ModelConfigMode.ManualPaths;
            _autoPanel.Visibility = isManual ? Visibility.Collapsed : Visibility.Visible;
            _manualPanel.Visibility = isManual ? Visibility.Visible : Visibility.Collapsed;

            if (isManual)
            {
                _ditPathBox.Text = state.ManualDitPath ?? "";
                _tePathBox.Text = state.ManualTePath ?? "";
                _vaePathBox.Text = state.ManualVaePath ?? "";
                _loraDirBox.Text = state.ManualLoraDir ?? "";
                _editLoraPathBox.Text = state.ManualEditLoraPath ?? "";
                RefreshManualValidation();
                return;
            }

            if (state.CatalogResult == null)
            {
                ulong vram = state.EnvReport != null ? state.EnvReport.MaxCompatibleVramBytes : 0;
                _catalogStatusText = "正在从 ModelScope 获取模型列表...";
                Task.Run(() => ModelCatalog.FetchCatalog(vram)).ContinueWith(t =>
                {
                    _root.Dispatcher.Invoke(() =>
                    {
                        if (t.Exception == null && t.Result != null)
                        {
                            _state.CatalogResult = t.Result;
                            PopulateCatalog(t.Result);
                        }
                    });
                });
            }
            else if (_ditCombo.Items.Count == 0)
            {
                PopulateCatalog(state.CatalogResult);
            }
        }

        private void PopulateCatalog(ModelCatalogResult cat)
        {
            string modelsRoot = _state != null ? Path.Combine(_state.InstallDir, "models") : "models";
            _catalogStatusText = cat.StatusMessage + "\n下载目标目录: " + modelsRoot;
            _ditCombo.Items.Clear();
            _teCombo.Items.Clear();
            _vaeCombo.Items.Clear();
            _loraCheckPanel.Children.Clear();
            _loraChecks.Clear();

            int ditRec = 0, teRec = 0, vaeRec = 0;
            foreach (ModelCatalogItem item in cat.Items)
            {
                string label = item.IsRecommended ? (item.DisplayLabel + " [推荐]") : item.DisplayLabel;
                ComboBoxItem cbi = new ComboBoxItem { Content = label, ToolTip = item.Description, Tag = item };
                if (item.Category == ModelCategory.DiT)
                {
                    if (item.IsRecommended) ditRec = _ditCombo.Items.Count;
                    _ditCombo.Items.Add(cbi);
                }
                else if (item.Category == ModelCategory.TextEncoder)
                {
                    if (item.IsRecommended) teRec = _teCombo.Items.Count;
                    _teCombo.Items.Add(cbi);
                }
                else if (item.Category == ModelCategory.VAE)
                {
                    if (item.IsRecommended) vaeRec = _vaeCombo.Items.Count;
                    _vaeCombo.Items.Add(cbi);
                }
            }

            // Render EditLoRA first (recommended / checked by default), then optional LoRA
            foreach (ModelCatalogItem item in cat.Items)
            {
                if (item.Category != ModelCategory.EditLoRA) continue;
                string lbl = item.IsRecommended ? (item.DisplayLabel + " [推荐 · 图像编辑]") : item.DisplayLabel;
                CheckBox chk = new CheckBox
                {
                    Content = lbl,
                    ToolTip = item.Description,
                    Tag = item,
                    IsChecked = item.IsRecommended,
                    Margin = new Thickness(0, 2, 0, 4)
                };
                chk.SetResourceReference(FrameworkElement.StyleProperty, "FluentCheckBoxStyle");
                chk.Checked += (s, e) => UpdateTotalSize();
                chk.Unchecked += (s, e) => UpdateTotalSize();
                _loraChecks.Add(chk);
                _loraCheckPanel.Children.Add(chk);
            }
            foreach (ModelCatalogItem item in cat.Items)
            {
                if (item.Category != ModelCategory.LoRA) continue;
                CheckBox chk = new CheckBox { Content = item.DisplayLabel, ToolTip = item.Description, Tag = item, Margin = new Thickness(0, 2, 0, 4) };
                chk.SetResourceReference(FrameworkElement.StyleProperty, "FluentCheckBoxStyle");
                chk.Checked += (s, e) => UpdateTotalSize();
                chk.Unchecked += (s, e) => UpdateTotalSize();
                _loraChecks.Add(chk);
                _loraCheckPanel.Children.Add(chk);
            }

            if (_ditCombo.Items.Count > 0) _ditCombo.SelectedIndex = ditRec;
            if (_teCombo.Items.Count > 0) _teCombo.SelectedIndex = teRec;
            if (_vaeCombo.Items.Count > 0) _vaeCombo.SelectedIndex = vaeRec;
            UpdateTotalSize();
        }

        private List<DownloadTaskItem> BuildSelectedDownloadTasks()
        {
            List<DownloadTaskItem> list = new List<DownloadTaskItem>();
            if (_state == null) return list;
            string modelsRoot = Path.Combine(_state.InstallDir, "models");

            ComboBox[] combos = new ComboBox[] { _ditCombo, _teCombo, _vaeCombo };
            foreach (ComboBox cb in combos)
            {
                ComboBoxItem sel = cb.SelectedItem as ComboBoxItem;
                ModelCatalogItem item = sel != null ? sel.Tag as ModelCatalogItem : null;
                if (item != null)
                {
                    list.Add(new DownloadTaskItem
                    {
                        CatalogItem = item,
                        DestinationPath = Path.Combine(modelsRoot, item.LocalSubDir, item.FileName)
                    });
                }
            }
            foreach (CheckBox chk in _loraChecks)
            {
                if (chk.IsChecked == true)
                {
                    ModelCatalogItem item = chk.Tag as ModelCatalogItem;
                    if (item != null)
                    {
                        list.Add(new DownloadTaskItem
                        {
                            CatalogItem = item,
                            DestinationPath = Path.Combine(modelsRoot, item.LocalSubDir, item.FileName)
                        });
                    }
                }
            }
            return list;
        }

        private void UpdateTotalSize()
        {
            long sum = 0;
            foreach (DownloadTaskItem t in BuildSelectedDownloadTasks())
            {
                sum += Math.Max(0, t.CatalogItem.SizeBytes);
            }
            _totalSizeText.Text = string.Format("预计下载总大小: {0}", FluentTheme.FormatBytes((ulong)sum));
        }

        private void StartDownload()
        {
            if (_isDownloading || _state == null) return;
            List<DownloadTaskItem> tasks = BuildSelectedDownloadTasks();
            if (tasks.Count == 0) return;

            _isDownloading = true;
            _downloadBtn.IsEnabled = false;
            _pauseBtn.Visibility = Visibility.Visible;
            _pauseBtn.Content = "暂停";
            _cancelDlBtn.Visibility = Visibility.Visible;
            _dlProgressBar.Visibility = Visibility.Visible;
            ((Grid)_dlProgressBar.Tag).Visibility = Visibility.Visible;
            if (_host != null) _host.RefreshNavButtons();

            _dlCts = new CancellationTokenSource();
            _downloader = new ModelDownloader();
            CancellationToken ct = _dlCts.Token;

            Task.Run(() => _downloader.DownloadAll(
                tasks,
                ct,
                (info) =>
                {
                    _root.Dispatcher.BeginInvoke(new Action(() =>
                    {
                        double pct = info.OverallTotal > 0 ? (info.OverallBytes * 100.0 / info.OverallTotal) : 0;
                        _dlProgressBar.Value = Math.Min(100, pct);
                        _dlProgressText.Text = string.Format(
                            "[{0}/{1}] {2} ({3} / {4})",
                            info.CurrentIndex,
                            info.TotalFiles,
                            info.CurrentFileName,
                            FluentTheme.FormatBytes((ulong)info.OverallBytes),
                            FluentTheme.FormatBytes((ulong)info.OverallTotal));
                        _dlSpeedText.Text = info.StatusText == "已暂停"
                            ? "已暂停"
                            : string.Format("{0}/s  剩余 {1:mm\\:ss}", FluentTheme.FormatBytes((ulong)Math.Max(0, info.SpeedBytesPerSec)), info.Eta);
                    }));
                },
                null)).ContinueWith(t =>
            {
                _root.Dispatcher.Invoke(() =>
                {
                    _isDownloading = false;
                    _downloadBtn.IsEnabled = true;
                    _pauseBtn.Visibility = Visibility.Collapsed;
                    _cancelDlBtn.Visibility = Visibility.Collapsed;

                    if (t.IsCanceled || (t.Exception != null && t.Exception.GetBaseException() is OperationCanceledException))
                    {
                        _dlProgressText.Text = "下载已取消（已下载部分保留为 .part，下次可断点续传）";
                        _dlSpeedText.Text = "";
                    }
                    else if (t.Exception != null)
                    {
                        _dlProgressText.Text = "下载失败: " + t.Exception.GetBaseException().Message;
                        _dlSpeedText.Text = "";
                    }
                    else
                    {
                        _dlProgressBar.Value = 100;
                        _dlProgressText.Text = string.Format("全部 {0} 个模型下载完成，已存入 models 目录！", t.Result.Count);
                        _dlSpeedText.Text = "完成";
                        _state.DownloadedModelFiles = t.Result;
                        _state.ModelsDownloadedNow = true;
                        SaveModelConfigToDisk(_state);
                    }
                    if (_host != null) _host.RefreshNavButtons();
                });
            });
        }

        private void TogglePause()
        {
            if (_downloader == null) return;
            if (_downloader.IsPaused)
            {
                _downloader.Resume();
                _pauseBtn.Content = "暂停";
            }
            else
            {
                _downloader.Pause();
                _pauseBtn.Content = "继续";
            }
        }

        private void CancelDownload()
        {
            if (_dlCts != null)
            {
                try { _dlCts.Cancel(); } catch { }
            }
        }

        public void CancelDownloadIfRunning()
        {
            if (_isDownloading) CancelDownload();
        }

        private static void SaveModelConfigToDisk(SetupState state)
        {
            string iniPath = Path.Combine(state.InstallDir, "config.ini");
            ConfigIniWriter.Write(iniPath, state.BuildCmossConfig());
            if (state.Manifest != null)
            {
                foreach (string f in state.DownloadedModelFiles)
                {
                    if (!state.Manifest.DownloadedModelFiles.Contains(f))
                    {
                        state.Manifest.DownloadedModelFiles.Add(f);
                    }
                }
                state.Manifest.Save(state.InstallDir);
            }
        }

        private void DownloadEditLoraInline()
        {
            if (_isDownloading || _state == null) return;
            ModelCatalogItem item = ModelCatalog.GetDefaultEditLoraItem(_state.CatalogResult);
            if (item == null) return;

            string destDir = Path.Combine(_state.InstallDir, "models", "edit_loras");
            Directory.CreateDirectory(destDir);
            string destPath = Path.Combine(destDir, item.FileName);

            _isDownloading = true;
            _dlEditLoraBtn.IsEnabled = false;
            _dlEditLoraStatusText.Text = "正在连接 ModelScope 下载编辑 LoRA...";
            if (_host != null) _host.RefreshNavButtons();

            _dlCts = new CancellationTokenSource();
            _downloader = new ModelDownloader();
            List<DownloadTaskItem> tasks = new List<DownloadTaskItem>
            {
                new DownloadTaskItem { CatalogItem = item, DestinationPath = destPath }
            };

            Task.Run(() => _downloader.DownloadAll(
                tasks,
                _dlCts.Token,
                (info) =>
                {
                    _root.Dispatcher.BeginInvoke(new Action(() =>
                    {
                        double pct = info.OverallTotal > 0 ? (info.OverallBytes * 100.0 / info.OverallTotal) : 0;
                        _dlEditLoraStatusText.Text = string.Format("下载中 {0:F0}% ({1} / {2})",
                            Math.Min(100, pct),
                            FluentTheme.FormatBytes((ulong)info.OverallBytes),
                            FluentTheme.FormatBytes((ulong)info.OverallTotal));
                    }));
                },
                null)).ContinueWith(t =>
            {
                _root.Dispatcher.Invoke(() =>
                {
                    _isDownloading = false;
                    _dlEditLoraBtn.IsEnabled = true;
                    if (t.Exception != null)
                    {
                        _dlEditLoraStatusText.Text = "下载失败: " + t.Exception.GetBaseException().Message;
                    }
                    else
                    {
                        _editLoraPathBox.Text = destPath;
                        _dlEditLoraStatusText.Text = "已下载并自动填入路径";
                    }
                    if (_host != null) _host.RefreshNavButtons();
                });
            });
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            if (_isDownloading) return false;

            if (state.ModelMode == ModelConfigMode.ManualPaths)
            {
                state.ManualDitPath = (_ditPathBox.Text ?? "").Trim();
                state.ManualTePath = (_tePathBox.Text ?? "").Trim();
                state.ManualVaePath = (_vaePathBox.Text ?? "").Trim();
                state.ManualLoraDir = (_loraDirBox.Text ?? "").Trim();
                state.ManualEditLoraPath = (_editLoraPathBox.Text ?? "").Trim();
            }

            // Ensure default models\loras and models\edit_loras directories always exist
            Directory.CreateDirectory(Path.Combine(state.InstallDir, "models", "loras"));
            Directory.CreateDirectory(Path.Combine(state.InstallDir, "models", "edit_loras"));

            SaveModelConfigToDisk(state);
            return true;
        }
    }
}
