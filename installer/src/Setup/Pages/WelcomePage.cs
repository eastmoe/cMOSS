using System;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Shapes;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class WelcomePage : IWizardPage
    {
        private readonly StackPanel _root;
        private readonly StackPanel _freshPanel;
        private readonly StackPanel _existingPanel;
        private readonly TextBlock _verText;
        private readonly TextBlock _existingTitleText;

        private Border _upgradeCard;
        private Border _reconfigCard;
        private Border _upgradeRing;
        private Border _reconfigRing;
        private Ellipse _upgradeDot;
        private Ellipse _reconfigDot;

        private string _existingHelpText = "";
        private SetupState _state;
        private IWizardHost _host;

        public string StepTitle { get { return "欢迎"; } }
        public string PageTitle { get { return "欢迎使用 cMOSS 安装向导"; } }
        public string PageSubtitle { get { return "原生 Windows 本地 MOSS-Image 推理程序与 WebUI"; } }
        public string NextButtonText
        {
            get
            {
                return (_state != null && _state.HasValidExistingInstall && _state.WorkflowMode == InstallWorkflowMode.UpgradePreserveConfig)
                    ? "开始升级"
                    : "下一步";
            }
        }
        public bool CanGoBack { get { return false; } }
        public bool CanGoNext { get { return true; } }
        public bool IsBusy { get { return false; } }
        public UIElement View { get { return _root; } }

        public WelcomePage()
        {
            _root = new StackPanel();

            // Minimal brand strip
            StackPanel brandRow = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(2, 0, 0, 16) };
            UIElement logo = FluentTheme.CreateBrandLogo(36);
            Border logoWrap = new Border { Margin = new Thickness(0, 0, 12, 0), VerticalAlignment = VerticalAlignment.Center, Child = logo };
            brandRow.Children.Add(logoWrap);

            TextBlock brand = FluentTheme.CreateText("cMOSS", 20, true);
            brand.Margin = new Thickness(0, 0, 10, 0);
            brand.VerticalAlignment = VerticalAlignment.Center;
            brandRow.Children.Add(brand);

            _verText = new TextBlock { FontSize = 11.5, FontWeight = FontWeights.SemiBold };
            _verText.SetResourceReference(TextBlock.ForegroundProperty, "InfoBrush");
            Border verBadge = new Border
            {
                CornerRadius = new CornerRadius(4),
                Padding = new Thickness(8, 3, 8, 3),
                VerticalAlignment = VerticalAlignment.Center,
                Child = _verText
            };
            verBadge.SetResourceReference(Border.BackgroundProperty, "InfoBgBrush");
            brandRow.Children.Add(verBadge);

            _root.Children.Add(brandRow);

            // Existing install panel
            _existingPanel = new StackPanel { Visibility = Visibility.Collapsed };
            StackPanel exHeader = new StackPanel { Orientation = Orientation.Horizontal, Margin = new Thickness(0, 0, 0, 12) };
            _existingTitleText = FluentTheme.CreateText("检测到本机已安装 cMOSS", 13.5, true);
            exHeader.Children.Add(_existingTitleText);
            exHeader.Children.Add(FluentTheme.CreateHelpButton("当前安装信息", () => _existingHelpText));
            _existingPanel.Children.Add(exHeader);

            _upgradeCard = BuildModeCard(
                "保留配置快速升级",
                "仅更新程序本体与运行时，跳过后续配置步骤",
                true,
                out _upgradeRing,
                out _upgradeDot,
                "保留配置升级说明",
                "• 保留现有的安装目录、计算后端、config.ini、模型文件、输出图片与快捷方式。\n" +
                "• 无需经过环境检测、目录、模型与网络配置等步骤，点击“开始升级”即可直接完成升级。",
                () => SelectWorkflow(InstallWorkflowMode.UpgradePreserveConfig));
            _existingPanel.Children.Add(_upgradeCard);

            _reconfigCard = BuildModeCard(
                "重新配置并安装",
                "重新选择目录、组件、模型路径与网络服务设置",
                false,
                out _reconfigRing,
                out _reconfigDot,
                "重新配置说明",
                "• 运行完整的 11 步安装向导，并自动预填当前已有的目录、模型路径与端口设置。\n" +
                "• 不会删除您已下载的模型和生成的图片输出。",
                () => SelectWorkflow(InstallWorkflowMode.Reconfigure));
            _existingPanel.Children.Add(_reconfigCard);

            _root.Children.Add(_existingPanel);

            // Fresh install feature cards
            _freshPanel = new StackPanel();
            _freshPanel.Children.Add(CreateFeatureItem("高性能原生 GPU 推理", "支持 NVIDIA CUDA 12.9 (CUTLASS / SM70 Volta) 与 AMD ROCm 10.2，支持 FP16、INT8 ConvRot 与 GGUF 量化模型。"));
            _freshPanel.Children.Add(CreateFeatureItem("一体化模型配置与网络服务", "支持从 ModelScope 一键自动下载配置模型，或直接复用已有的 ComfyUI 模型目录，安装即可启动 WebUI。"));
            _freshPanel.Children.Add(CreateFeatureItem("绿色安全的用户目录安装", "默认安装至 %LOCALAPPDATA%\\Programs\\cMOSS\\，无需管理员权限；并在“图片”文件夹自动创建 cMOSS Outputs 快捷入口。"));
            _root.Children.Add(_freshPanel);
        }

        private Border BuildModeCard(
            string title,
            string desc,
            bool showRecommended,
            out Border ring,
            out Ellipse dot,
            string helpTitle,
            string helpBody,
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
            Grid helpBtn = FluentTheme.CreateHelpButton(helpTitle, helpBody);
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

        private static Border CreateFeatureItem(string title, string desc)
        {
            StackPanel sp = new StackPanel();
            TextBlock t = FluentTheme.CreateText(title, 13.5, true);
            t.Margin = new Thickness(0, 0, 0, 3);
            sp.Children.Add(t);
            sp.Children.Add(FluentTheme.CreateText(desc, 12.5, false, "TextSecondaryBrush"));
            return FluentTheme.CreateCard(sp, new Thickness(15, 12, 15, 12), new Thickness(0, 0, 0, 10));
        }

        private void SelectWorkflow(InstallWorkflowMode mode)
        {
            if (_state != null) _state.WorkflowMode = mode;
            UpdateVisuals();
            if (_host != null) _host.OnWorkflowModeChanged();
        }

        private void UpdateVisuals()
        {
            bool isUpgrade = _state != null && _state.WorkflowMode == InstallWorkflowMode.UpgradePreserveConfig;
            ApplyCardVisual(_upgradeCard, _upgradeRing, _upgradeDot, isUpgrade);
            ApplyCardVisual(_reconfigCard, _reconfigRing, _reconfigDot, !isUpgrade);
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
            _verText.Text = "v" + state.Version;

            if (state.HasValidExistingInstall && state.ExistingInstall != null)
            {
                _existingPanel.Visibility = Visibility.Visible;
                _freshPanel.Visibility = Visibility.Collapsed;

                string oldVer = string.IsNullOrEmpty(state.ExistingInstall.Version) ? "未知" : state.ExistingInstall.Version;
                string backend = string.IsNullOrEmpty(state.SelectedBackend) ? "CUDA" : state.SelectedBackend;
                bool hasIni = File.Exists(System.IO.Path.Combine(state.InstallDir, "config.ini"));

                _existingTitleText.Text = string.Format("检测到本机已安装 cMOSS v{0}", oldVer);
                _existingHelpText = string.Format(
                    "• 安装位置: {0}\n" +
                    "• 当前后端: {1}\n" +
                    "• 配置文件: {2}",
                    state.InstallDir,
                    backend,
                    hasIni ? "存在 config.ini" : "未找到 config.ini（将按默认生成）");

                UpdateVisuals();
            }
            else
            {
                _existingPanel.Visibility = Visibility.Collapsed;
                _freshPanel.Visibility = Visibility.Visible;
            }
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            return true;
        }
    }
}
