using System;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Shapes;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class ModelModePage : IWizardPage
    {
        private readonly StackPanel _root;
        private Border _autoCard;
        private Border _manualCard;
        private Border _skipCard;
        private Border _autoRing;
        private Border _manualRing;
        private Border _skipRing;
        private Ellipse _autoDot;
        private Ellipse _manualDot;
        private Ellipse _skipDot;
        private string _autoHelpText = "";
        private string _manualHelpText = "";
        private string _skipHelpText = "";
        private SetupState _state;

        public string StepTitle { get { return "模型方式"; } }
        public string PageTitle { get { return "选择模型配置方式"; } }
        public string PageSubtitle { get { return "选择获取或关联推理模型的方式"; } }
        public string NextButtonText { get { return (_state != null && _state.ModelMode == ModelConfigMode.Skip) ? "跳过并继续" : "下一步"; } }
        public bool CanGoBack { get { return _state == null || !_state.CoreInstallSucceeded; } }
        public bool CanGoNext { get { return true; } }
        public bool IsBusy { get { return false; } }
        public UIElement View { get { return _root; } }

        private IWizardHost _host;

        public ModelModePage()
        {
            _root = new StackPanel();

            _autoCard = BuildModeCard(
                "自动从 ModelScope 下载模型",
                "从魔搭社区自动下载所需模型至安装目录并写入配置",
                true,
                out _autoRing,
                out _autoDot,
                "自动下载说明",
                () => _autoHelpText,
                () => SelectMode(ModelConfigMode.AutoDownload));
            _root.Children.Add(_autoCard);

            _manualCard = BuildModeCard(
                "手动选择已有本地模型路径",
                "直接复用本机或 ComfyUI 已有的模型文件与目录",
                false,
                out _manualRing,
                out _manualDot,
                "手动路径说明",
                () => _manualHelpText,
                () => SelectMode(ModelConfigMode.ManualPaths));
            _root.Children.Add(_manualCard);

            _skipCard = BuildModeCard(
                "暂不配置模型（稍后手动放入）",
                "跳过模型配置，先完成安装与网络服务设置",
                false,
                out _skipRing,
                out _skipDot,
                "暂不配置说明",
                () => _skipHelpText,
                () => SelectMode(ModelConfigMode.Skip));
            _root.Children.Add(_skipCard);
        }

        private Border BuildModeCard(
            string title,
            string desc,
            bool showRecommended,
            out Border ring,
            out Ellipse dot,
            string helpTitle,
            Func<string> getHelpText,
            Action onClick)
        {
            Grid outer = new Grid();
            outer.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            outer.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            outer.Children.Add(FluentTheme.CreateRadioDot(out ring, out dot));

            StackPanel sp = new StackPanel();
            Grid.SetColumn(sp, 1);

            Grid head = new Grid { Margin = new Thickness(0, 0, 0, 4) };
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            head.Children.Add(FluentTheme.CreateText(title, 14.5, true));
            Grid helpBtn = FluentTheme.CreateHelpButton(helpTitle, getHelpText);
            Grid.SetColumn(helpBtn, 1);
            head.Children.Add(helpBtn);

            if (showRecommended)
            {
                Border badge = FluentTheme.CreateBadge("推荐", "SuccessBrush", "SuccessBgBrush");
                badge.HorizontalAlignment = HorizontalAlignment.Right;
                Grid.SetColumn(badge, 2);
                head.Children.Add(badge);
            }
            sp.Children.Add(head);

            sp.Children.Add(FluentTheme.CreateText(desc, 12.5, false, "TextSecondaryBrush"));

            outer.Children.Add(sp);

            Border card = new Border
            {
                CornerRadius = new CornerRadius(8),
                BorderThickness = new Thickness(2),
                Padding = new Thickness(18, 14, 18, 14),
                Margin = new Thickness(0, 0, 0, 12),
                Cursor = Cursors.Hand,
                Child = outer
            };
            FluentTheme.AttachSafeCardClick(card, null, onClick);
            return card;
        }

        private void SelectMode(ModelConfigMode mode)
        {
            if (_state != null) _state.ModelMode = mode;
            UpdateVisuals();
            if (_host != null) _host.RefreshNavButtons();
        }

        private void UpdateVisuals()
        {
            ModelConfigMode mode = _state != null ? _state.ModelMode : ModelConfigMode.AutoDownload;
            ApplyCardVisual(_autoCard, _autoRing, _autoDot, mode == ModelConfigMode.AutoDownload);
            ApplyCardVisual(_manualCard, _manualRing, _manualDot, mode == ModelConfigMode.ManualPaths);
            ApplyCardVisual(_skipCard, _skipRing, _skipDot, mode == ModelConfigMode.Skip);
        }

        private static void ApplyCardVisual(Border card, Border ring, Ellipse dot, bool selected)
        {
            card.SetResourceReference(Border.BackgroundProperty, selected ? "AccentTintBrush" : "CardSurfaceBrush");
            card.SetResourceReference(Border.BorderBrushProperty, selected ? "AccentBrush" : "CardBorderBrush");
            ring.SetResourceReference(Border.BorderBrushProperty, selected ? "AccentBrush" : "ControlBottomBorderBrush");
            dot.Visibility = selected ? Visibility.Visible : Visibility.Collapsed;
        }

        public void OnEnter(SetupState state, IWizardHost host)
        {
            _state = state;
            _host = host;

            string modelsDir = System.IO.Path.Combine(state.InstallDir, "models");
            string vramNote = "";
            if (state.EnvReport != null && state.EnvReport.MaxCompatibleVramBytes > 0)
            {
                vramNote = string.Format("\n• 已检测显存 {0}，将自动匹配推荐精度版本", FluentTheme.FormatBytes(state.EnvReport.MaxCompatibleVramBytes));
            }
            _autoHelpText = string.Format(
                "• 从 ModelScope (comfy-org/moss-image) 下载 DiT、Qwen3.5-9B 文本编码器与 FLUX.2 VAE\n" +
                "• 支持 HTTP 断点续传与暂停/继续\n" +
                "• 模型将保存至: {0}{1}",
                modelsDir, vramNote);
            _manualHelpText = string.Format(
                "• 可分别选择 DiT / TE / VAE 文件或目录，或一键导入 ComfyUI 的 models 目录\n" +
                "• 未选择 LoRA 路径时，默认使用 {0}\\loras",
                modelsDir);
            _skipHelpText = string.Format(
                "• 预先生成 config.ini 与默认目录 {0}\\{{diffusion_models,text_encoders,vae,loras}}\n" +
                "• 之后可将模型放入对应目录或直接编辑 config.ini",
                modelsDir);

            UpdateVisuals();
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            if (state.ModelMode == ModelConfigMode.Skip)
            {
                Directory.CreateDirectory(System.IO.Path.Combine(state.InstallDir, "models", "loras"));
                string iniPath = System.IO.Path.Combine(state.InstallDir, "config.ini");
                ConfigIniWriter.Write(iniPath, state.BuildCmossConfig());
            }
            return true;
        }
    }
}
