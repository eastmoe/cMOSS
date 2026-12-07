using System;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Shapes;
using cMOSS.Installer.Common;

namespace cMOSS.Installer.Setup.Pages
{
    internal sealed class ComponentPage : IWizardPage
    {
        private readonly StackPanel _root;
        private Border _cudaCard;
        private Border _rocmCard;
        private Border _cudaRing;
        private Border _rocmRing;
        private Ellipse _cudaDot;
        private Ellipse _rocmDot;
        private Border _cudaBadge;
        private Border _rocmBadge;
        private TextBlock _cudaRecText;
        private TextBlock _rocmRecText;
        private string _cudaHelpText = "";
        private string _rocmHelpText = "";
        private Border _adviceBanner;
        private TextBlock _adviceText;
        private SetupState _state;

        public string StepTitle { get { return "组件选择"; } }
        public string PageTitle { get { return "选择 GPU 计算组件"; } }
        public string PageSubtitle { get { return "选择与本机显卡匹配的原生 GPU 推理后端"; } }
        public string NextButtonText { get { return "开始安装"; } }
        public bool CanGoBack { get { return true; } }
        public bool CanGoNext { get { return true; } }
        public bool IsBusy { get { return false; } }
        public UIElement View { get { return _root; } }

        public ComponentPage()
        {
            _root = new StackPanel();

            _cudaCard = BuildOptionCard(
                "NVIDIA CUDA 12.9",
                out _cudaRing,
                out _cudaDot,
                out _cudaBadge,
                out _cudaRecText,
                "NVIDIA CUDA 12.9 说明",
                () => _cudaHelpText,
                () => SelectBackend("CUDA"));
            _root.Children.Add(_cudaCard);

            _rocmCard = BuildOptionCard(
                "AMD ROCm 10.2 (HIP)",
                out _rocmRing,
                out _rocmDot,
                out _rocmBadge,
                out _rocmRecText,
                "AMD ROCm 10.2 说明",
                () => _rocmHelpText,
                () => SelectBackend("ROCm"));
            _root.Children.Add(_rocmCard);

            _adviceText = FluentTheme.CreateText("", 12.5, false, "TextSecondaryBrush");
            StackPanel advPanel = new StackPanel();
            advPanel.Children.Add(FluentTheme.CreateText("硬件匹配提示", 13, true));
            advPanel.Children.Add(_adviceText);
            _adviceBanner = new Border
            {
                CornerRadius = new CornerRadius(8),
                BorderThickness = new Thickness(1),
                Padding = new Thickness(14, 10, 14, 10),
                Margin = new Thickness(0, 4, 0, 0),
                Visibility = Visibility.Collapsed,
                Child = advPanel
            };
            _adviceBanner.SetResourceReference(Border.BackgroundProperty, "WarningBgBrush");
            _adviceBanner.SetResourceReference(Border.BorderBrushProperty, "CardBorderBrush");
            _root.Children.Add(_adviceBanner);
        }

        private Border BuildOptionCard(
            string title,
            out Border radioRing,
            out Ellipse radioDot,
            out Border recBadge,
            out TextBlock recText,
            string helpTitle,
            Func<string> getHelpText,
            Action onClick)
        {
            Grid outer = new Grid();
            outer.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            outer.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            Grid radio = FluentTheme.CreateRadioDot(out radioRing, out radioDot);
            outer.Children.Add(radio);

            StackPanel sp = new StackPanel();
            Grid.SetColumn(sp, 1);

            Grid head = new Grid { Margin = new Thickness(0, 0, 0, 4) };
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            head.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            head.Children.Add(FluentTheme.CreateText(title, 15, true));

            Grid helpBtn = FluentTheme.CreateHelpButton(helpTitle, getHelpText);
            Grid.SetColumn(helpBtn, 1);
            head.Children.Add(helpBtn);

            recBadge = FluentTheme.CreateBadge("推荐", "SuccessBrush", "SuccessBgBrush");
            recBadge.Visibility = Visibility.Collapsed;
            recBadge.HorizontalAlignment = HorizontalAlignment.Right;
            Grid.SetColumn(recBadge, 2);
            head.Children.Add(recBadge);
            sp.Children.Add(head);

            recText = FluentTheme.CreateText("", 12.5, false, "TextSecondaryBrush");
            sp.Children.Add(recText);

            outer.Children.Add(sp);

            Border card = new Border
            {
                CornerRadius = new CornerRadius(8),
                BorderThickness = new Thickness(2),
                Padding = new Thickness(16, 14, 16, 14),
                Margin = new Thickness(0, 0, 0, 12),
                Cursor = Cursors.Hand,
                Child = outer
            };
            FluentTheme.AttachSafeCardClick(card, null, onClick);
            return card;
        }

        private void SelectBackend(string backend)
        {
            if (_state != null) _state.SelectedBackend = backend;
            UpdateSelectionVisuals();
        }

        private void UpdateSelectionVisuals()
        {
            string sel = (_state != null ? _state.SelectedBackend : "CUDA");
            bool isCuda = sel == "CUDA";

            _cudaCard.SetResourceReference(Border.BackgroundProperty, isCuda ? "AccentTintBrush" : "CardSurfaceBrush");
            _cudaCard.SetResourceReference(Border.BorderBrushProperty, isCuda ? "AccentBrush" : "CardBorderBrush");
            _cudaRing.SetResourceReference(Border.BorderBrushProperty, isCuda ? "AccentBrush" : "ControlBottomBorderBrush");
            _cudaDot.Visibility = isCuda ? Visibility.Visible : Visibility.Collapsed;

            _rocmCard.SetResourceReference(Border.BackgroundProperty, !isCuda ? "AccentTintBrush" : "CardSurfaceBrush");
            _rocmCard.SetResourceReference(Border.BorderBrushProperty, !isCuda ? "AccentBrush" : "CardBorderBrush");
            _rocmRing.SetResourceReference(Border.BorderBrushProperty, !isCuda ? "AccentBrush" : "ControlBottomBorderBrush");
            _rocmDot.Visibility = !isCuda ? Visibility.Visible : Visibility.Collapsed;

            if (_state != null && _state.EnvReport != null)
            {
                string rec = _state.EnvReport.RecommendedBackend;
                _cudaBadge.Visibility = (rec == "CUDA") ? Visibility.Visible : Visibility.Collapsed;
                _rocmBadge.Visibility = (rec == "ROCm") ? Visibility.Visible : Visibility.Collapsed;

                if (_state.EnvReport.HasAnyCompatibleGpu && sel != rec)
                {
                    _adviceBanner.Visibility = Visibility.Visible;
                    _adviceText.Text = string.Format("环境检测推荐 {0} 版本；您当前选择了 {1}，请确认本机拥有对应的可用显卡与驱动。", rec, sel);
                }
                else
                {
                    _adviceBanner.Visibility = Visibility.Collapsed;
                }
            }
        }

        public void OnEnter(SetupState state, IWizardHost host)
        {
            _state = state;
            PayloadSourceInfo cuSrc = PayloadInstaller.ResolvePayloadSource(state.Version, "CUDA");
            PayloadSourceInfo rocmSrc = PayloadInstaller.ResolvePayloadSource(state.Version, "ROCm");

            _cudaHelpText = string.Format(
                "• 适用显卡: NVIDIA GeForce / Tesla / RTX（计算能力 5.0+，驱动 >= 580）\n" +
                "• 包含文件: cmoss.exe (CUTLASS + SM70 Volta 内核) 与 cudart64_12.dll\n" +
                "• 安装包来源: {0} ({1})",
                cuSrc.Description, FluentTheme.FormatBytes((ulong)cuSrc.EstimatedBytes));

            _rocmHelpText = string.Format(
                "• 适用显卡: AMD Radeon RX 6000/7000/9000 及 Radeon 780M/890M 等\n" +
                "• 包含文件: cmoss.exe (HIP 内核)、amdhip64_7.dll、amd_comgr.dll、rocm_kpack.dll\n" +
                "• 安装包来源: {0} ({1})",
                rocmSrc.Description, FluentTheme.FormatBytes((ulong)rocmSrc.EstimatedBytes));

            string cudaGpuName = null;
            string rocmGpuName = null;
            if (state.EnvReport != null)
            {
                foreach (GpuInfo g in state.EnvReport.Gpus)
                {
                    if (g.RecommendedBackend == "CUDA" && string.IsNullOrEmpty(cudaGpuName)) cudaGpuName = g.Name;
                    if (g.RecommendedBackend == "ROCm" && string.IsNullOrEmpty(rocmGpuName)) rocmGpuName = g.Name;
                }
            }

            _cudaRecText.Text = !string.IsNullOrEmpty(cudaGpuName)
                ? ("检测到兼容显卡: " + cudaGpuName)
                : "适用于 NVIDIA 独立显卡";
            _rocmRecText.Text = !string.IsNullOrEmpty(rocmGpuName)
                ? ("检测到兼容显卡: " + rocmGpuName)
                : "适用于 AMD 独立或集成显卡";

            UpdateSelectionVisuals();
        }

        public bool OnNext(SetupState state, IWizardHost host)
        {
            return true;
        }
    }
}
